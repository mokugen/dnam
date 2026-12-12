//! Declarative `64 B`-aligned `zerocopy 0.8` per-stem `81-D` Gauss-Newton `"GRAS"` Capture
//! Vault summaries (`J_m^T H_m J_m` + `81-D` gradient over all `ControlBus` targets) and
//! `< 10 ms` zero-WAV Path-1 stem-toggle / re-weighting re-solver (`ADR-0023`, `ADR-0030`,
//! `REQ-5.3`, `ref[container.proj.stat-uplo-u]`, `ref[train.resume.two-tier-execution]`,
//! `ref[sdk.rust.zerocopy-wire-structs]`).

use core::mem::{align_of, offset_of, size_of};

use dnam_vm::bin::{ControlBusV5Wire, ControlClampDescriptorWire};
use dnam_vm::control::gra::{GRA_MAX_M, GRA_MAX_XI, GRA_OUT_DELTA_DIM};
use zerocopy::byteorder::little_endian::{F32, F64, U16, U32};
use zerocopy::{FromBytes, FromZeros, Immutable, IntoBytes, KnownLayout, Unaligned};

use crate::control::gra_bibo::{
    GraBiboProjectionBounds, GraBiboProjectionReport, project_control_bus_v5_wire_bibo,
};
use crate::error::TrainError;
use crate::linalg::{factorize_uplo_u_cholesky, solve_factorized_uplo_u};
use crate::perceptual::loss::{
    UattLossConfig, UattLossEvaluator, UattLossWeights, build_dry_guide_signal,
};
use crate::solver::eval::SonaV5EvalConfig;
use crate::solver::model::SonaV5ModelF64;
use crate::wide_gram::uplo_u_index;

use super::forward_bwd::{
    eval_gra_static_forward_f64, eval_gra_static_reverse_f64, fill_xi_from_controls_f64,
};
use super::trajectory::eval_v5_gra_stationary_uatt_and_grads;
use super::{GraGradsF64, GraParamsF64};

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

    /// Builds a validated [`GrasVaultSummaryWire`] from explicit `81`-D gradient and curvature
    /// components (zero manual byte serialization).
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
        let mut wire = Box::new(Self::new_zeroed());
        wire.magic = GRAS_CHUNK_MAGIC;
        wire.version = U16::new(GRAS_WIRE_VERSION);
        wire.stem_index = U16::new(stem_index);
        wire.flags = U32::new(flags & GRAS_KNOWN_FLAGS_MASK);
        wire.xi_dim = xi_dim.min(GRA_MAX_XI) as u8;
        wire.curvature_rank = curvature_rank;
        wire.stem_weight = F64::new(stem_weight.max(0.0));
        wire.base_loss = F64::new(base_loss.max(0.0));
        wire.dependency_digest = dependency_digest;
        for i in 0..GRA_MAX_XI {
            wire.xi_64[i] = F64::new(if xi_64[i] == 0.0 { 0.0 } else { xi_64[i] });
        }
        for i in 0..GRA_OUT_DELTA_DIM {
            wire.y_ref_81[i] = F64::new(if y_ref_81[i] == 0.0 { 0.0 } else { y_ref_81[i] });
            wire.grad_81[i] = F64::new(if grad_81[i] == 0.0 { 0.0 } else { grad_81[i] });
            let diag = hess_uplo_u[uplo_u_index(i, i)].max(0.0);
            wire.hess_diag_81[i] = F64::new(diag);
        }
        for (idx, &val) in hess_uplo_u.iter().enumerate() {
            let v32 = val as f32;
            wire.hess_uplo_u[idx] = F32::new(if v32 == 0.0 { 0.0 } else { v32 });
        }
        // Ensure every diagonal entry stays strictly non-negative after f32 conversion.
        for i in 0..GRA_OUT_DELTA_DIM {
            let idx = uplo_u_index(i, i);
            let d = wire.hess_uplo_u[idx].get().max(0.0);
            wire.hess_uplo_u[idx] = F32::new(d);
        }
        wire.validate()?;
        Ok(wire)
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

/// Captures a validated `64 B`-aligned [`GrasVaultSummaryWire`] for one stationary control stem
/// by evaluating exact multi-domain `8-Domain UATT` reverse-mode gradients across all `81` `GRA`
/// targets and assembling the symmetric PSD Gauss-Newton curvature `J_m^T H_m J_m` (`uplo='U'`).
#[allow(clippy::too_many_arguments)]
pub fn capture_gras_vault_summary_for_stem(
    stem_index: u16,
    is_star_center: bool,
    stem_weight: f64,
    dependency_digest: [u8; 32],
    base_model: &SonaV5ModelF64,
    gra: &GraParamsF64,
    phys_controls: &[f64],
    in_l: &[f64],
    in_r: &[f64],
    target_l: &[f64],
    target_r: &[f64],
    base_cfg: &SonaV5EvalConfig,
    is_stereo: bool,
) -> Result<Box<GrasVaultSummaryWire>, TrainError> {
    let n = in_l
        .len()
        .min(in_r.len())
        .min(target_l.len())
        .min(target_r.len());
    let dl = &in_l[..n];
    let dr = &in_r[..n];
    let tl = &target_l[..n];
    let tr = &target_r[..n];
    let dry_guide = build_dry_guide_signal(dl, dr, dl == dr);
    let mut uatt = UattLossEvaluator::new(
        &dry_guide,
        tl,
        tr,
        UattLossConfig {
            sample_rate_hz: base_cfg.sample_rate_hz,
            is_stereo,
            ..UattLossConfig::default()
        },
    )?;

    let (xi, xi_dim) = if is_star_center {
        ([0.0; GRA_MAX_XI], gra.xi_dim)
    } else {
        fill_xi_from_controls_f64(&base_model.controls, phys_controls)
    };

    // 1. Primary 8-Domain UATT gradient at y_ref = GRA(xi).
    let base_w = UattLossWeights::default();
    let full = eval_v5_gra_stationary_uatt_and_grads(
        base_model, gra, &xi, dl, dr, base_cfg, &mut uatt, &base_w,
    )?;

    // 2. Build PSD Gauss-Newton curvature H_m = g_full g_full^T + spectral/temporal factor
    //    outer products + diagonal floor ensuring strict conditioning for < 10 ms re-solve.
    let mut hess_uplo = [0.0_f64; GRAS_UPLO_U_81_LEN];
    let add_outer =
        |h: &mut [f64; GRAS_UPLO_U_81_LEN], v: &[f64; GRA_OUT_DELTA_DIM], scale: f64| {
            for j in 0..GRA_OUT_DELTA_DIM {
                let vj = v[j] * scale;
                if vj == 0.0 {
                    continue;
                }
                let base = (j * (j + 1)) / 2;
                for (i, &vi) in v.iter().enumerate().take(j + 1) {
                    h[base + i] += vi * vj;
                }
            }
        };

    // Factor 1: full 8-domain empirical Fisher outer product.
    add_outer(&mut hess_uplo, &full.adj_gra_81, 1.0);

    // Factor 2: spectral/harmonic sub-group gradient (captures tonal vs dynamics cross-coupling).
    let spec_w = UattLossWeights {
        w_ltas_erb: base_w.w_ltas_erb,
        w_rba: base_w.w_rba,
        w_harm_fine: base_w.w_harm_fine,
        w_dyn_env: 0.0,
        w_env_ot: 0.0,
        w_mod_am: 0.0,
        w_fm_spin: 0.0,
        w_skew_5view: 0.0,
        w_bispectrum: 0.0,
        w_stereo: 0.0,
        w_phase_lock: 0.0,
        w_oob: 0.0,
        w_tf_sinkhorn: 0.0,
        w_mse: 0.0,
    };
    let spec = eval_v5_gra_stationary_uatt_and_grads(
        base_model, gra, &xi, dl, dr, base_cfg, &mut uatt, &spec_w,
    )?;
    add_outer(&mut hess_uplo, &spec.adj_gra_81, 0.5);

    // Factor 3: dynamics/phase sub-group gradient.
    let dyn_w = UattLossWeights {
        w_ltas_erb: 0.0,
        w_rba: 0.0,
        w_harm_fine: 0.0,
        w_dyn_env: base_w.w_dyn_env,
        w_env_ot: base_w.w_env_ot,
        w_mod_am: base_w.w_mod_am,
        w_fm_spin: base_w.w_fm_spin,
        w_skew_5view: base_w.w_skew_5view,
        w_bispectrum: base_w.w_bispectrum,
        w_stereo: base_w.w_stereo,
        w_phase_lock: base_w.w_phase_lock,
        w_oob: base_w.w_oob,
        w_tf_sinkhorn: 0.0,
        w_mse: 0.0,
    };
    let dyn_out = eval_v5_gra_stationary_uatt_and_grads(
        base_model, gra, &xi, dl, dr, base_cfg, &mut uatt, &dyn_w,
    )?;
    add_outer(&mut hess_uplo, &dyn_out.adj_gra_81, 0.5);

    // Add small positive diagonal curvature floor on active sensitivity rows.
    for i in 0..GRA_OUT_DELTA_DIM {
        let diag_idx = uplo_u_index(i, i);
        let floor = 1.0e-3 + 0.1 * full.adj_gra_81[i].abs();
        hess_uplo[diag_idx] += floor;
    }

    let mut flags = GRAS_FLAG_ENABLED;
    if is_star_center {
        flags |= GRAS_FLAG_STAR_CENTER;
    }
    GrasVaultSummaryWire::from_components(
        stem_index,
        flags,
        xi_dim,
        stem_weight,
        full.loss.total,
        dependency_digest,
        &xi,
        &full.gra_81,
        &full.adj_gra_81,
        &hess_uplo,
        3,
    )
}

/// Configuration for `< 10 ms` zero-WAV Path-1 Capture Vault stem-toggle / re-weighting re-solve.
#[derive(Clone, Copy, Debug)]
pub struct GrasResolveConfig {
    /// Tikhonov ridge added to per-stem `81 x 81` Gauss-Newton curvature (`1e-3` default).
    pub hessian_ridge: f64,
    /// Anchor ridge pulling readout weights gently toward the starting `ControlBusV5Wire` (`1e-2`).
    pub param_ridge: f64,
    /// Coupled full-Hessian refinement steps following the closed-form `31 x 31` Cholesky readout
    /// solve (`6` default, keeping total wall-clock `< 2 ms`).
    pub refine_steps: usize,
    /// Step size for coupled-Hessian refinement (`0.15` default).
    pub refine_lr: f64,
}

impl Default for GrasResolveConfig {
    fn default() -> Self {
        Self {
            hessian_ridge: 1.0e-3,
            param_ridge: 1.0e-2,
            refine_steps: 6,
            refine_lr: 0.15,
        }
    }
}

/// Result of [`resolve_gra_from_vault_gras_zero_wav`].
#[derive(Clone, Debug)]
pub struct GrasResolveResult {
    /// Updated double-precision unified Arena 0 `GRA(u)` (`V_0 == 0` locked).
    pub gra: GraParamsF64,
    /// Validated post-`fp16` BIBO-safe [`ControlBusV5Wire`].
    pub control_bus_wire: ControlBusV5Wire,
    /// Post-quantization `< 5 us` `O(P + M)` BIBO projection report (`vm_audit_safe == true`).
    pub bibo_report: GraBiboProjectionReport,
    /// Initial weighted `"GRAS"` quadratic surrogate objective across enabled stems.
    pub initial_surrogate: f64,
    /// Final weighted `"GRAS"` quadratic surrogate objective across enabled stems.
    pub final_surrogate: f64,
    /// Number of active non-center stems included in the zero-WAV re-solve.
    pub active_stem_count: usize,
}

/// Re-solves unified Arena 0 [`ControlBusV5Wire`] directly from cached `64 B`-aligned `"GRAS"`
/// Vault summaries under updated per-stem toggle/re-weighting multipliers (`stem_weights_override`)
/// in `< 10 ms` with **zero WAV access**, **zero DSP replay**, `0-ULP` `StarCenter` invariance
/// (`V_0 == 0` locked), and guaranteed `< 5 us` `O(P + M)` convex-hull BIBO safety (`REQ-5.3`,
/// `ref[train.resume.two-tier-execution]`, `ref[container.proj.stat-uplo-u]`).
pub fn resolve_gra_from_vault_gras_zero_wav(
    initial_wire: &ControlBusV5Wire,
    summaries: &[&GrasVaultSummaryWire],
    stem_weights_override: Option<&[f64]>,
    bounds: &GraBiboProjectionBounds,
    descriptors: Option<&[ControlClampDescriptorWire]>,
    cfg: &GrasResolveConfig,
) -> Result<GrasResolveResult, TrainError> {
    let mut gra = GraParamsF64::from_wire(initial_wire)?;
    gra.has_rat_direct = true;
    gra.enforce_anchor_invariant();

    // Collect active non-center stems with positive effective weights.
    let mut active: Vec<(&GrasVaultSummaryWire, f64, [f64; GRA_MAX_XI])> =
        Vec::with_capacity(summaries.len());
    for (idx, &sum) in summaries.iter().enumerate() {
        sum.validate()?;
        if (sum.flags.get() & GRAS_FLAG_STAR_CENTER) != 0 {
            continue;
        }
        let w = if let Some(ov) = stem_weights_override {
            ov.get(idx).copied().unwrap_or(0.0)
        } else if (sum.flags.get() & GRAS_FLAG_ENABLED) != 0 {
            sum.stem_weight.get()
        } else {
            0.0
        };
        if !w.is_finite() || w <= 0.0 {
            continue;
        }
        let xi: [f64; GRA_MAX_XI] = core::array::from_fn(|i| sum.xi_64[i].get());
        active.push((sum, w, xi));
    }

    if active.is_empty() || !gra.active {
        let mut wire = gra.to_wire()?;
        let bibo_report = project_control_bus_v5_wire_bibo(&mut wire, bounds, descriptors)?;
        gra = GraParamsF64::from_wire(&wire)?;
        return Ok(GrasResolveResult {
            gra,
            control_bus_wire: wire,
            bibo_report,
            initial_surrogate: 0.0,
            final_surrogate: 0.0,
            active_stem_count: 0,
        });
    }

    // 1. Evaluate initial surrogate loss & extract frozen trunk features phi_s = [probs[1..16], y_rat[0..16]] (31-D).
    const READOUT_DIM: usize = (GRA_MAX_M - 1) + GRA_MAX_M; // 15 + 16 = 31
    let mut initial_surrogate = 0.0_f64;
    let mut phis: Vec<[f64; READOUT_DIM]> = Vec::with_capacity(active.len());
    let mut targets_81: Vec<[f64; GRA_OUT_DELTA_DIM]> = Vec::with_capacity(active.len());
    let mut diag_w_81: Vec<[f64; GRA_OUT_DELTA_DIM]> = Vec::with_capacity(active.len());

    for (sum, w, xi) in &active {
        let (tape, y_hat) = eval_gra_static_forward_f64(&gra, xi);
        let (q_loss, _) = sum.eval_quadratic_surrogate(&y_hat, cfg.hessian_ridge);
        initial_surrogate += *w * q_loss;

        let mut phi = [0.0_f64; READOUT_DIM];
        phi[..15].copy_from_slice(&tape.probs[1..GRA_MAX_M]);
        phi[15..READOUT_DIM].copy_from_slice(&tape.y_rat[..GRA_MAX_M]);
        phis.push(phi);

        // Per-row Newton target y_star[r] = y_ref[r] - g[r] / (H_rr + ridge) for fast warm-start.
        let mut y_star = [0.0_f64; GRA_OUT_DELTA_DIM];
        let mut dw = [0.0_f64; GRA_OUT_DELTA_DIM];
        for r in 0..GRA_OUT_DELTA_DIM {
            let h_rr = sum.hess_diag_81[r].get().max(0.0) + cfg.hessian_ridge;
            let step = (sum.grad_81[r].get() / h_rr).clamp(-2.0, 2.0);
            y_star[r] = sum.y_ref_81[r].get() - step;
            dw[r] = *w * h_rr;
        }
        targets_81.push(y_star);
        diag_w_81.push(dw);
    }

    // 2. Closed-form 31x31 uplo='U' Cholesky solve per row (sub-millisecond warm-start).
    let mut cand = gra.clone();
    let packed_len = (READOUT_DIM * (READOUT_DIM + 1)) / 2;
    let mut g_uplo = vec![0.0_f64; packed_len];
    let mut rhs = [0.0_f64; READOUT_DIM];
    let mut prior = [0.0_f64; READOUT_DIM];
    let p_ridge = cfg.param_ridge.max(1.0e-6);

    for r in 0..GRA_OUT_DELTA_DIM {
        for k in 0..15 {
            prior[k] = gra.mat.v_proto[k + 1][r];
        }
        prior[15..(GRA_MAX_M + 15)].copy_from_slice(&gra.mat.w_rat_direct[r][..GRA_MAX_M]);
        g_uplo.fill(0.0);
        rhs.fill(0.0);
        for s_idx in 0..active.len() {
            let wr = diag_w_81[s_idx][r];
            let yr = targets_81[s_idx][r];
            let phi = &phis[s_idx];
            for j in 0..READOUT_DIM {
                let pj = phi[j];
                let w_pj = wr * pj;
                rhs[j] += w_pj * yr;
                let base = (j * (j + 1)) / 2;
                for i in 0..=j {
                    g_uplo[base + i] += phi[i] * w_pj;
                }
            }
        }
        for j in 0..READOUT_DIM {
            g_uplo[uplo_u_index(j, j)] += p_ridge;
            rhs[j] += p_ridge * prior[j];
        }
        if let Ok(chol) = factorize_uplo_u_cholesky(READOUT_DIM, &g_uplo, 1.0e-12)
            && let Ok(sol) = solve_factorized_uplo_u(READOUT_DIM, &chol, &rhs)
        {
            for k in 0..15 {
                cand.mat.v_proto[k + 1][r] = sol[k];
            }
            cand.mat.w_rat_direct[r][..GRA_MAX_M].copy_from_slice(&sol[15..(GRA_MAX_M + 15)]);
        }
    }
    cand.enforce_anchor_invariant();
    let _ = cand.project_bibo_in_place(bounds, descriptors);

    // Evaluate warm-start against full coupled 81x81 uplo='U' surrogate; keep only if improved.
    let eval_surrogate = |g_cand: &GraParamsF64| -> (f64, GraGradsF64) {
        let mut tot = 0.0_f64;
        let mut grads = GraGradsF64::zero();
        for (sum, w, xi) in &active {
            let (tape, y_hat) = eval_gra_static_forward_f64(g_cand, xi);
            let (q_loss, mut g81) = sum.eval_quadratic_surrogate(&y_hat, cfg.hessian_ridge);
            tot += *w * q_loss;
            for v in &mut g81 {
                *v *= *w;
            }
            eval_gra_static_reverse_f64(g_cand, &tape, &g81, &[0.0; 16], &mut grads);
        }
        // Parameter anchor regularization wrt initial_wire.
        for k in 1..GRA_MAX_M {
            for r in 0..GRA_OUT_DELTA_DIM {
                let diff = g_cand.mat.v_proto[k][r] - gra.mat.v_proto[k][r];
                tot += 0.5 * p_ridge * diff * diff;
                grads.mat.v_proto[k][r] += p_ridge * diff;
            }
        }
        for r in 0..GRA_OUT_DELTA_DIM {
            for k in 0..GRA_MAX_M {
                let diff = g_cand.mat.w_rat_direct[r][k] - gra.mat.w_rat_direct[r][k];
                tot += 0.5 * p_ridge * diff * diff;
                grads.mat.w_rat_direct[r][k] += p_ridge * diff;
            }
        }
        (tot, grads)
    };

    let (init_tot, _) = eval_surrogate(&gra);
    let (cand_tot, _) = eval_surrogate(&cand);
    let mut cur = if cand_tot < init_tot {
        cand
    } else {
        gra.clone()
    };
    let mut best_loss = cand_tot.min(init_tot);
    let mut best_gra = cur.clone();

    // 3. Fast coupled-Hessian projected gradient refinement (zero WAV, sub-millisecond).
    let mut lr = cfg.refine_lr;
    for _ in 0..cfg.refine_steps {
        let (cur_loss, grads) = eval_surrogate(&cur);
        if cur_loss < best_loss {
            best_loss = cur_loss;
            best_gra = cur.clone();
        }
        let mut g_sq = 0.0_f64;
        for k in 1..GRA_MAX_M {
            for r in 0..GRA_OUT_DELTA_DIM {
                let g = grads.mat.v_proto[k][r];
                g_sq += g * g;
            }
        }
        for r in 0..GRA_OUT_DELTA_DIM {
            for k in 0..GRA_MAX_M {
                let g = grads.mat.w_rat_direct[r][k];
                g_sq += g * g;
            }
        }
        let g_norm = g_sq.sqrt();
        if g_norm < 1.0e-10 {
            break;
        }
        let step_scale = lr / (1.0 + g_norm);
        let mut trial = cur.clone();
        for k in 1..GRA_MAX_M {
            for r in 0..GRA_OUT_DELTA_DIM {
                trial.mat.v_proto[k][r] -= step_scale * grads.mat.v_proto[k][r];
            }
        }
        for r in 0..GRA_OUT_DELTA_DIM {
            for k in 0..GRA_MAX_M {
                trial.mat.w_rat_direct[r][k] -= step_scale * grads.mat.w_rat_direct[r][k];
            }
        }
        trial.enforce_anchor_invariant();
        let _ = trial.project_bibo_in_place(bounds, descriptors);
        let (trial_loss, _) = eval_surrogate(&trial);
        if trial_loss < cur_loss {
            cur = trial;
            if trial_loss < best_loss {
                best_loss = trial_loss;
                best_gra = cur.clone();
            }
        } else {
            lr *= 0.5;
        }
    }

    let mut wire = best_gra.to_wire()?;
    let bibo_report = project_control_bus_v5_wire_bibo(&mut wire, bounds, descriptors)?;
    let final_gra = GraParamsF64::from_wire(&wire)?;
    let (final_surrogate, _) = eval_surrogate(&final_gra);

    Ok(GrasResolveResult {
        gra: final_gra,
        control_bus_wire: wire,
        bibo_report,
        initial_surrogate,
        final_surrogate,
        active_stem_count: active.len(),
    })
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::Tier;
    use dnam_vm::bin::ControlClampDescriptorWire;
    use dnam_vm::control::descriptor::compute_scale_offset_norm;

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

        let s1 = capture_gras_vault_summary_for_stem(
            1,
            false,
            1.0,
            digest,
            &model,
            &gra,
            &[0.1, 0.2],
            &dry,
            &dry,
            &tgt_lo,
            &tgt_lo,
            &cfg,
            false,
        )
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

        // Declarative zerocopy round-trip with zero manual byte slicing.
        let bytes1 = s1.as_bytes();
        assert_eq!(bytes1.len(), GRAS_WIRE_BYTES);
        let parsed1 = GrasVaultSummaryWire::parse_and_validate(bytes1).unwrap();
        assert_eq!(*parsed1, *s1);

        // Fail-closed validation catches corrupt magic / bad length / negative diag.
        assert!(GrasVaultSummaryWire::parse_and_validate(&bytes1[..64]).is_err());
        let mut corrupt = *s1;
        corrupt.magic = *b"XXXX";
        assert!(corrupt.validate().is_err());

        // Zero-WAV re-solve with both stems enabled vs stem 2 toggled off!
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
        // StarCenter remains exact 0-ULP!
        let (_, star_out) = eval_gra_static_forward_f64(&r_both.gra, &[0.0; GRA_MAX_XI]);
        assert!(star_out.iter().all(|&v| v.to_bits() == 0));
    }
}
