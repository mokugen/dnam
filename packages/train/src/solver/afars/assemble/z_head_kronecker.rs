//! `< 1 ms` Factored Block-Kronecker `z_head` Functional-`VarPro` kernel and deterministic
//! settings-writeback helper (`ADR-0030`, `REQ-5.6`, `ref[train.pipeline.control-projection-fit]`).
//!
//! Jointly refines `AFARS` `z_head[0..8]` spline knots, switch rows, and clique octants directly
//! against per-block `8 x 8` audio Grams `A_b` (`< 180 KiB`, never materializing a dense
//! `680 x 680` Hessian) via `3..=5` Block-Diagonal Cholesky-PCG sweeps:
//! - Strictly masks 1D curves to `curve_idx < 16` (`AFARS_CURVE1D_Z_HEAD_COUNT`).
//! - Pins `y_{p, anchor_idx} === 0.0` at `0-ULP` and applies `-12 dB` `PiSSA-DoRA` radial gating
//!   on Head `0` (preserving exact `z_head[0] = -1.0` linear mute at `<= -18 dB`).
//! - Quantizes solved knot vectors via curvature-ordered `fp16` Babai Nearest-Plane, derives
//!   warped Fritsch–Carlson `s_knots`, certifies via `< 1.5 us` Bernstein BIBO, and gates strictly
//!   on non-regressive audio/UATT loss.
//! - Writes evaluated wire `z_head` + normalized `diag(A_w)` back into solved setting records so
//!   downstream `"GRAS"` capsules remain bit-consistent at `+0 B` wire format delta.

mod basis;
mod extract;

use std::collections::BTreeMap;

use dnam_vm::Tier;
use dnam_vm::bin::{
    AFARS_CURVE1D_Z_HEAD_COUNT, AFARS_MAX_KNOTS, AFARS_Z_HEAD_DIM, ControlBusAfarsV5Wire,
};
use dnam_vm::control::afars::eval_afars_wire_point_f32;
use dnam_vm::math::{f32_to_fp16, fp16_to_f32};
use zerocopy::byteorder::little_endian::U16;

use crate::control::afars_bibo::{
    AfarsBiboProjectionReport, build_afars_physical_bases_from_model,
    project_afars_wire_bibo_in_place,
};
use crate::error::TrainError;
use crate::linalg::cholesky::{factorize_uplo_u_cholesky, solve_factorized_uplo_u};
use crate::solver::model::SonaV5ModelF64;
use crate::solver::varpro::babai_nearest_plane_uplo_u_fp16_pinned;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::super::homotopy::PerSettingSolveResult;
use super::super::stem::{AfarsControlMeta, AfarsControlStem};
use super::de_boor::enforce_warped_fritsch_carlson_slopes_f32;
use super::spline_1d::compute_fritsch_carlson_slopes;

use basis::{
    BasisSlot, KroneckerOperator, build_active_z_head_basis, eval_sparse_basis_at,
    radial_head0_gate, read_initial_z_basis,
};
pub use extract::{eval_wire_z_head_block_loss, extract_kronecker_audio_blocks};
use extract::{is_strip0_head0_aligned_with_base, wire_has_scalar_gain_target};

/// Sweep audio block length (`64` samples ~ `1.33 ms` at `48 kHz`, matching `3 kHz` cadence).
pub const KRONECKER_SWEEP_BLOCK_FRAMES: usize = 64;
/// Maximum retained per-block `8 x 8` Grams keeping block storage strictly `< 180 KiB`.
pub const MAX_KRONECKER_BLOCKS: usize = 384;
/// Hard byte ceiling (`180 KiB`) on retained [`KroneckerAudioBlock`] workspace memory.
pub const MAX_KRONECKER_BLOCK_STORAGE_BYTES: usize = 180 * 1024;
/// Default number of Block-Diagonal Cholesky-PCG sweeps (`3..=5`).
pub const DEFAULT_KRONECKER_PCG_SWEEPS: usize = 5;
/// Maximum `|z_head[m]|` magnitude bound during Kronecker polish (matching `z_head_varpro`).
const MAX_KRONECKER_Z_ABS: f64 = 15.5;
const PACKED_UPLO_8: usize = uplo_u_packed_len(AFARS_Z_HEAD_DIM);

const _: () = assert!(PACKED_UPLO_8 == 36);
const _: () = assert!(AFARS_CURVE1D_Z_HEAD_COUNT == 16);
const _: () = assert!(DEFAULT_KRONECKER_PCG_SWEEPS >= 3 && DEFAULT_KRONECKER_PCG_SWEEPS <= 5);
const _: () = assert!(
    MAX_KRONECKER_BLOCKS * core::mem::size_of::<KroneckerAudioBlock>()
        <= MAX_KRONECKER_BLOCK_STORAGE_BYTES
);

/// One compact `8 x 8` audio Gram block `A_b = H_b^T W_b H_b` (`uplo='U'`) and residual RHS
/// `r_b = H_b^T W_b (y_b - y_base_b)` for a stationary stem or `64`-sample sweep block.
#[derive(Clone, Debug)]
pub struct KroneckerAudioBlock {
    /// Source stem index (`0..N`) for deterministic per-setting `diag(A_w)` aggregation.
    pub stem_index: u16,
    /// Discrete switch tuple active during this audio block.
    pub switch_opts: [u8; 16],
    /// Normalized continuous knob vector `[-1, +1]` active during this audio block.
    pub u_norm: [f32; 16],
    /// Packed `8 x 8` `uplo='U'` `Strip 0` readout audio Gram `A_b`.
    pub gram_uplo: [f64; PACKED_UPLO_8],
    /// Right-hand side `r_b = H_b^T W_b (y_target - y_base)` for `z_head[0..8]`.
    pub rhs: [f64; AFARS_Z_HEAD_DIM],
    /// Uncorrected block residual energy `||W_b^{1/2} (y_target - y_base)||^2`.
    pub base_residual_energy: f64,
    /// Weighted target energy `||W_b^{1/2} y_target||^2` for normalized loss scaling.
    pub target_energy: f64,
    /// Relative target RMS in dB vs `ReferencePivot` (drives `-12 dB` Head-`0` radial gate).
    pub rel_rms_db: Option<f64>,
    /// Positive block weight (`stem_weight * window_weight`).
    pub weight: f64,
}

/// Configuration for `< 1 ms` Factored Block-Kronecker `z_head` Functional-`VarPro` polish.
#[derive(Clone, Copy, Debug)]
pub struct KroneckerZHeadPolishConfig {
    /// Active compilation tier (`Lite..Ultra`).
    pub tier: Tier,
    /// Training sample rate in Hz (`48_000.0`).
    pub sample_rate_hz: f64,
    /// Oversampling factor (`1` or `2`).
    pub oversample_factor: u16,
    /// Warmup frame count skipped at stem start.
    pub warmup_frames: usize,
    /// True when stereo L/R audio channels are active.
    pub is_stereo: bool,
    /// Number of Block-Diagonal Cholesky-PCG sweeps (`3..=5`, default `5`).
    pub pcg_sweeps: usize,
    /// Apply `-12 dB` `PiSSA-DoRA` radial gate on Head `0` (`true`).
    pub enable_radial_gate: bool,
    /// Relative proximal ridge anchoring unexcited modes to initial wire values (`1e-4`).
    pub ridge_rel: f64,
    /// Relative second-difference smoothness penalty along 1D `z_head` curves (`1e-3`).
    pub smooth_mu: f64,
}

impl Default for KroneckerZHeadPolishConfig {
    fn default() -> Self {
        Self {
            tier: Tier::Ultra,
            sample_rate_hz: 48_000.0,
            oversample_factor: 1,
            warmup_frames: 256,
            is_stereo: false,
            pcg_sweeps: DEFAULT_KRONECKER_PCG_SWEEPS,
            enable_radial_gate: true,
            ridge_rel: 1.0e-4,
            smooth_mu: 1.0e-3,
        }
    }
}

/// Diagnostic summary returned by [`polish_afars_z_head_kronecker_from_blocks`].
#[derive(Clone, Debug)]
pub struct KroneckerZHeadPolishReport {
    /// True when candidate `wire` cleared `< 1.5 us` BIBO and did not regress audio/UATT loss.
    pub accepted: bool,
    /// Composite audio/UATT loss prior to Block-Kronecker polish.
    pub uatt_before: f64,
    /// Composite audio/UATT loss after `fp16` Babai + Fritsch–Carlson + BIBO projection.
    pub uatt_after: f64,
    /// Number of Block-Diagonal Cholesky-PCG sweeps executed (`0..=5`).
    pub pcg_sweeps_run: usize,
    /// Number of active `z_head` basis functions (`<= 105`, masked to `curve_idx < 16`).
    pub num_basis: usize,
    /// Number of compact `8 x 8` audio Gram blocks consumed (`<= 384`).
    pub num_blocks: usize,
    /// Peak byte footprint of retained audio Gram blocks (`<= 180 KiB`).
    pub peak_block_bytes: usize,
    /// Number of blocks where Head `0` was hard-locked (`>= -12 dB` radial gate).
    pub head0_gated_blocks: usize,
    /// Authoritative `< 1.5 us` Bernstein convex-box BIBO report on the final wire.
    pub bibo_report: AfarsBiboProjectionReport,
    /// Deterministic per-stem normalized `diag(A_w)` (`stem_index`, `[f32; 8]`) for settings writeback.
    pub per_setting_diag_a: Vec<(u16, [f32; AFARS_Z_HEAD_DIM])>,
}

/// Aggregates deterministic per-stem normalized `diag(A_w)` (`[f32; 8]`) from `blocks` for
/// downstream `"GRAS"` capsule writeback (`+0 B` wire delta).
fn aggregate_per_setting_diag_a(blocks: &[KroneckerAudioBlock]) -> Vec<(u16, [f32; 8])> {
    let mut acc: BTreeMap<u16, ([f64; AFARS_Z_HEAD_DIM], f64)> = BTreeMap::new();
    for blk in blocks {
        if !blk.weight.is_finite() || blk.weight <= 0.0 {
            continue;
        }
        let entry = acc
            .entry(blk.stem_index)
            .or_insert(([0.0; AFARS_Z_HEAD_DIM], 0.0));
        for k in 0..AFARS_Z_HEAD_DIM {
            entry.0[k] += blk.weight * blk.gram_uplo[uplo_u_index(k, k)].max(0.0);
        }
        entry.1 += blk.weight * blk.target_energy.max(1.0e-12);
    }
    acc.into_iter()
        .map(|(stem_index, (diag, denom))| {
            let inv = 1.0 / denom.max(1.0e-12);
            let mut out = [1.0e-4_f32; AFARS_Z_HEAD_DIM];
            for k in 0..AFARS_Z_HEAD_DIM {
                out[k] = ((diag[k] * inv) as f32).clamp(1.0e-4, 1.0e6);
            }
            (stem_index, out)
        })
        .collect()
}

/// Executes `3..=5` Block-Diagonal Cholesky-PCG sweeps over `op` warm-started at `x_init`.
fn run_block_diag_cholesky_pcg(
    op: &KroneckerOperator<'_>,
    chol_factors: &[Vec<f64>],
    rhs: &[[f64; AFARS_Z_HEAD_DIM]],
    x_init: &[[f64; AFARS_Z_HEAD_DIM]],
    pcg_iters: usize,
) -> (Vec<[f64; AFARS_Z_HEAD_DIM]>, usize) {
    let n_basis = op.n_basis;
    let mut x = x_init.to_vec();
    let mut ax = vec![[0.0_f64; AFARS_Z_HEAD_DIM]; n_basis];
    op.apply(&x, &mut ax);

    let mut r_vec = vec![[0.0_f64; AFARS_Z_HEAD_DIM]; n_basis];
    let mut z_vec = vec![[0.0_f64; AFARS_Z_HEAD_DIM]; n_basis];
    let mut rz_old = 0.0_f64;
    for m in 0..n_basis {
        for k in 0..AFARS_Z_HEAD_DIM {
            r_vec[m][k] = rhs[m][k] - ax[m][k];
        }
        if let Ok(zm) = solve_factorized_uplo_u(AFARS_Z_HEAD_DIM, &chol_factors[m], &r_vec[m]) {
            for k in 0..AFARS_Z_HEAD_DIM {
                z_vec[m][k] = zm[k];
                rz_old += r_vec[m][k] * zm[k];
            }
        }
    }
    let mut p_vec = z_vec.clone();
    let mut ap_vec = vec![[0.0_f64; AFARS_Z_HEAD_DIM]; n_basis];
    let mut sweeps_run = 0_usize;

    for _iter in 0..pcg_iters {
        if rz_old <= 1.0e-24 || !rz_old.is_finite() {
            break;
        }
        op.apply(&p_vec, &mut ap_vec);
        let mut p_ap = 0.0_f64;
        for m in 0..n_basis {
            for k in 0..AFARS_Z_HEAD_DIM {
                p_ap += p_vec[m][k] * ap_vec[m][k];
            }
        }
        if p_ap <= 1.0e-24 || !p_ap.is_finite() {
            break;
        }
        let alpha = rz_old / p_ap;
        for m in 0..n_basis {
            for k in 0..AFARS_Z_HEAD_DIM {
                x[m][k] += alpha * p_vec[m][k];
                r_vec[m][k] -= alpha * ap_vec[m][k];
            }
            if op.lock_head0[m] {
                x[m][0] = x_init[m][0];
                r_vec[m][0] = 0.0;
            }
        }
        sweeps_run += 1;

        let mut rz_new = 0.0_f64;
        for m in 0..n_basis {
            if let Ok(zm) = solve_factorized_uplo_u(AFARS_Z_HEAD_DIM, &chol_factors[m], &r_vec[m]) {
                for k in 0..AFARS_Z_HEAD_DIM {
                    z_vec[m][k] = zm[k];
                    rz_new += r_vec[m][k] * zm[k];
                }
            }
        }
        if !rz_new.is_finite() || rz_new <= 1.0e-24 {
            break;
        }
        let beta = rz_new / rz_old;
        for m in 0..n_basis {
            for k in 0..AFARS_Z_HEAD_DIM {
                p_vec[m][k] = z_vec[m][k] + beta * p_vec[m][k];
            }
        }
        rz_old = rz_new;
    }
    (x, sweeps_run)
}

/// Packs PCG-solved `z_head` basis vectors into `cand` via `fp16` Babai Nearest-Plane, re-pins
/// `y[anchor_idx] === 0.0` (`0-ULP`), and derives warped Fritsch–Carlson `s_knots` on `0..16`.
fn pack_kronecker_solution_into_wire(
    cand: &mut ControlBusAfarsV5Wire,
    slots: &[BasisSlot],
    diag_blocks: &[[f64; PACKED_UPLO_8]],
    x: &[[f64; AFARS_Z_HEAD_DIM]],
    x_init: &[[f64; AFARS_Z_HEAD_DIM]],
    lock_head0: &[bool],
) {
    for (m, &slot) in slots.iter().enumerate() {
        let mut w_clamped = [0.0_f64; AFARS_Z_HEAD_DIM];
        for k in 0..AFARS_Z_HEAD_DIM {
            let v = x[m][k];
            w_clamped[k] = if v.is_finite() {
                v.clamp(-MAX_KRONECKER_Z_ABS, MAX_KRONECKER_Z_ABS)
            } else {
                x_init[m][k]
            };
        }
        let mut pinned = [false; AFARS_Z_HEAD_DIM];
        if lock_head0[m] {
            w_clamped[0] = x_init[m][0];
            pinned[0] = true;
        }
        let q = babai_nearest_plane_uplo_u_fp16_pinned(&diag_blocks[m], &w_clamped, &pinned)
            .unwrap_or_else(|_| w_clamped.to_vec());
        match slot {
            BasisSlot::SwitchRow { row } => {
                for k in 0..AFARS_Z_HEAD_DIM {
                    cand.sw_z_head_fp16[row][k] = U16::new(f32_to_fp16(q[k] as f32));
                }
            }
            BasisSlot::Curve1DKnot { curve, knot } => {
                for k in 0..AFARS_Z_HEAD_DIM {
                    cand.curve1d_z_head_fp16[curve][knot][k] = U16::new(f32_to_fp16(q[k] as f32));
                }
            }
            BasisSlot::CliqueOctant { clique, octant } => {
                for k in 0..AFARS_Z_HEAD_DIM {
                    cand.clique_z_head_fp16[clique][octant][k] = U16::new(f32_to_fp16(q[k] as f32));
                }
            }
        }
    }

    let n_curves = usize::from(cand.hdr.num_curves_1d).min(AFARS_CURVE1D_Z_HEAD_COUNT);
    for ci in 0..n_curves {
        let ch = &cand.curves_1d[ci];
        let n_k = usize::from(ch.num_knots).min(AFARS_MAX_KNOTS);
        if n_k < 2 {
            continue;
        }
        let anc = usize::from(ch.anchor_idx).min(n_k - 1);
        let knots = ch.knots_norm.map(|k| k.get());
        let pade_w: [f32; AFARS_MAX_KNOTS - 1] = ch.pade_w_fp16.map(|b| fp16_to_f32(b.get()));
        for mode in 0..AFARS_Z_HEAD_DIM {
            let mut y = [0.0_f32; AFARS_MAX_KNOTS];
            for k in 0..n_k {
                y[k] = if k == anc {
                    0.0
                } else {
                    fp16_to_f32(cand.curve1d_z_head_fp16[ci][k][mode].get())
                };
            }
            let mut s =
                compute_fritsch_carlson_slopes(&knots[..n_k], &y[..n_k], &pade_w[..(n_k - 1)]);
            enforce_warped_fritsch_carlson_slopes_f32(
                &knots,
                n_k,
                &y,
                &pade_w[..(n_k - 1)],
                &mut s,
            );
            for k in 0..n_k {
                cand.curve1d_z_head_fp16[ci][k][mode] = if k == anc {
                    U16::new(0)
                } else {
                    U16::new(f32_to_fp16(y[k]))
                };
                cand.curve1d_z_head_fp16[ci][AFARS_MAX_KNOTS + k][mode] =
                    U16::new(f32_to_fp16(s[k]));
            }
        }
    }
}

/// Executes the `< 1 ms` Factored Block-Kronecker `z_head` Functional-`VarPro` polish directly over
/// compact `8 x 8` [`KroneckerAudioBlock`] Grams (`< 180 KiB`, never materializing a dense
/// `680 x 680` matrix) via `3..=5` Block-Diagonal Cholesky-PCG sweeps, `fp16` Babai quantization,
/// warped Fritsch–Carlson slope derivation, `< 1.5 us` Bernstein BIBO certification, and strict
/// audio-loss non-regression gating (`ADR-0030`, `REQ-5.6`).
pub fn polish_afars_z_head_kronecker_from_blocks(
    board_model: &SonaV5ModelF64,
    wire: &mut ControlBusAfarsV5Wire,
    meta: &AfarsControlMeta,
    blocks: &[KroneckerAudioBlock],
    cfg: &KroneckerZHeadPolishConfig,
) -> Result<KroneckerZHeadPolishReport, TrainError> {
    let peak_block_bytes = core::mem::size_of_val(blocks);
    let per_setting_diag_a = aggregate_per_setting_diag_a(blocks);
    let bases = build_afars_physical_bases_from_model(board_model);
    let min_tau = if board_model.is_temporal_crossbar_coupled() {
        crate::control::stability::MIN_DELAY_CROSSBAR_SAMP as f32
    } else {
        crate::control::stability::MIN_DELAY_STANDALONE_SAMP as f32
    };
    let uatt_before = eval_wire_z_head_block_loss(wire, cfg.tier.index(), blocks);
    let basis = build_active_z_head_basis(wire);
    let n_basis = basis.slots.len();

    if n_basis == 0 || blocks.is_empty() {
        let bibo_report = project_afars_wire_bibo_in_place(
            wire,
            &meta.descriptors,
            cfg.tier,
            min_tau,
            Some(&bases),
        )?;
        return Ok(KroneckerZHeadPolishReport {
            accepted: false,
            uatt_before,
            uatt_after: uatt_before,
            pcg_sweeps_run: 0,
            num_basis: n_basis,
            num_blocks: blocks.len(),
            peak_block_bytes,
            head0_gated_blocks: 0,
            bibo_report,
            per_setting_diag_a,
        });
    }

    let radial_gate_active = cfg.enable_radial_gate
        && wire_has_scalar_gain_target(wire)
        && is_strip0_head0_aligned_with_base(board_model);
    let sparse_phi: Vec<Vec<(usize, f64)>> = blocks
        .iter()
        .map(|blk| eval_sparse_basis_at(wire, &basis, &blk.switch_opts, &blk.u_norm))
        .collect();
    let head0_gates: Vec<f64> = blocks
        .iter()
        .map(|blk| radial_head0_gate(blk.rel_rms_db, radial_gate_active))
        .collect();
    let head0_gated_blocks = head0_gates.iter().filter(|&&g| g == 0.0).count();

    let mut head0_unlocked = vec![false; n_basis];
    for (b_idx, phi_b) in sparse_phi.iter().enumerate() {
        if head0_gates[b_idx] > 0.0 {
            for &(m, _) in phi_b {
                head0_unlocked[m] = true;
            }
        }
    }
    let lock_head0: Vec<bool> = (0..n_basis)
        .map(|m| radial_gate_active && !head0_unlocked[m])
        .collect();

    let x_init = read_initial_z_basis(wire, &basis);
    let mut diag_blocks = vec![[0.0_f64; PACKED_UPLO_8]; n_basis];
    let mut rhs = vec![[0.0_f64; AFARS_Z_HEAD_DIM]; n_basis];
    for (b_idx, blk) in blocks.iter().enumerate() {
        let phi_b = &sparse_phi[b_idx];
        if phi_b.is_empty() || blk.weight <= 0.0 || !blk.weight.is_finite() {
            continue;
        }
        let g0 = head0_gates[b_idx];
        let w = blk.weight;
        for &(m, phi) in phi_b {
            let wp = w * phi;
            let wp2 = wp * phi;
            rhs[m][0] += wp * g0 * blk.rhs[0];
            for k in 1..AFARS_Z_HEAD_DIM {
                rhs[m][k] += wp * blk.rhs[k];
            }
            for c in 0..AFARS_Z_HEAD_DIM {
                let sc = if c == 0 { g0 } else { 1.0 };
                for r in 0..=c {
                    let sr = if r == 0 { g0 } else { 1.0 };
                    let idx = uplo_u_index(r, c);
                    diag_blocks[m][idx] += wp2 * sr * sc * blk.gram_uplo[idx];
                }
            }
        }
    }

    let mut global_max_diag = 0.0_f64;
    for dm in &diag_blocks {
        for k in 0..AFARS_Z_HEAD_DIM {
            global_max_diag = global_max_diag.max(dm[uplo_u_index(k, k)]);
        }
    }
    if global_max_diag <= 1.0e-18 {
        let bibo_report = project_afars_wire_bibo_in_place(
            wire,
            &meta.descriptors,
            cfg.tier,
            min_tau,
            Some(&bases),
        )?;
        return Ok(KroneckerZHeadPolishReport {
            accepted: false,
            uatt_before,
            uatt_after: uatt_before,
            pcg_sweeps_run: 0,
            num_basis: n_basis,
            num_blocks: blocks.len(),
            peak_block_bytes,
            head0_gated_blocks,
            bibo_report,
            per_setting_diag_a,
        });
    }

    let ridge_floor = (global_max_diag * cfg.ridge_rel.max(1.0e-8)).max(1.0e-12);
    let smooth_mu = global_max_diag * cfg.smooth_mu.max(0.0);
    let mut d2_diag = vec![0.0_f64; n_basis];
    for tr in &basis.d2_triples {
        if let Some(p) = tr.prev {
            d2_diag[p] += smooth_mu;
        }
        if let Some(m) = tr.mid {
            d2_diag[m] += 4.0 * smooth_mu;
        }
        if let Some(n) = tr.next {
            d2_diag[n] += smooth_mu;
        }
    }

    let mut ridge_per_basis = vec![ridge_floor; n_basis];
    let mut chol_factors: Vec<Vec<f64>> = Vec::with_capacity(n_basis);
    for m in 0..n_basis {
        let mut block_max = 0.0_f64;
        for k in 0..AFARS_Z_HEAD_DIM {
            block_max = block_max.max(diag_blocks[m][uplo_u_index(k, k)]);
        }
        let r_m = (block_max * cfg.ridge_rel.max(1.0e-8)).max(ridge_floor);
        ridge_per_basis[m] = r_m;
        for k in 0..AFARS_Z_HEAD_DIM {
            rhs[m][k] += r_m * x_init[m][k];
            diag_blocks[m][uplo_u_index(k, k)] += r_m + d2_diag[m];
        }
        if lock_head0[m] {
            rhs[m][0] = x_init[m][0];
            diag_blocks[m][uplo_u_index(0, 0)] = 1.0;
            for c in 1..AFARS_Z_HEAD_DIM {
                diag_blocks[m][uplo_u_index(0, c)] = 0.0;
            }
        }
        chol_factors.push(factorize_uplo_u_cholesky(
            AFARS_Z_HEAD_DIM,
            &diag_blocks[m],
            0.0,
        )?);
    }

    let op = KroneckerOperator {
        n_basis,
        blocks,
        sparse_phi: &sparse_phi,
        head0_gates: &head0_gates,
        lock_head0: &lock_head0,
        d2_triples: &basis.d2_triples,
        ridge_per_basis: &ridge_per_basis,
        smooth_mu,
    };
    let (x, sweeps_run) = run_block_diag_cholesky_pcg(
        &op,
        &chol_factors,
        &rhs,
        &x_init,
        cfg.pcg_sweeps.clamp(3, 5),
    );

    let mut cand = Box::new(*wire);
    pack_kronecker_solution_into_wire(
        &mut cand,
        &basis.slots,
        &diag_blocks,
        &x,
        &x_init,
        &lock_head0,
    );

    let bibo_cand = project_afars_wire_bibo_in_place(
        &mut cand,
        &meta.descriptors,
        cfg.tier,
        min_tau,
        Some(&bases),
    )?;
    let uatt_after = eval_wire_z_head_block_loss(&cand, cfg.tier.index(), blocks);
    let accepted = bibo_cand.vm_report.is_bibo_safe && uatt_after <= uatt_before + 1.0e-12;
    if accepted {
        *wire = *cand;
        Ok(KroneckerZHeadPolishReport {
            accepted: true,
            uatt_before,
            uatt_after,
            pcg_sweeps_run: sweeps_run,
            num_basis: n_basis,
            num_blocks: blocks.len(),
            peak_block_bytes,
            head0_gated_blocks,
            bibo_report: bibo_cand,
            per_setting_diag_a,
        })
    } else {
        let bibo_orig = project_afars_wire_bibo_in_place(
            wire,
            &meta.descriptors,
            cfg.tier,
            min_tau,
            Some(&bases),
        )?;
        Ok(KroneckerZHeadPolishReport {
            accepted: false,
            uatt_before,
            uatt_after: uatt_before,
            pcg_sweeps_run: sweeps_run,
            num_basis: n_basis,
            num_blocks: blocks.len(),
            peak_block_bytes,
            head0_gated_blocks,
            bibo_report: bibo_orig,
            per_setting_diag_a,
        })
    }
}

/// Convenience end-to-end wrapper extracting compact `8 x 8` [`KroneckerAudioBlock`]s from audio
/// stems and executing [`polish_afars_z_head_kronecker_from_blocks`].
pub fn polish_afars_z_head_kronecker_from_stems(
    board_model: &SonaV5ModelF64,
    wire: &mut ControlBusAfarsV5Wire,
    stems: &[AfarsControlStem<'_>],
    meta: &AfarsControlMeta,
    cfg: &KroneckerZHeadPolishConfig,
) -> Result<KroneckerZHeadPolishReport, TrainError> {
    let blocks = extract_kronecker_audio_blocks(board_model, wire, stems, meta, cfg)?;
    polish_afars_z_head_kronecker_from_blocks(board_model, wire, meta, &blocks, cfg)
}

/// Deterministic settings-writeback helper for downstream `"GRAS"` persistence (`+0 B` wire delta):
/// evaluates `eval_afars_wire_point_f32` at every setting's `(switch_opts, u_norm)`, shifts back
/// into the `Theta_board` frame by adding `absorbed_z_head`, writes `z_head_hat_per_strip[0]`,
/// and refreshes `z_head_prec[0]` from normalized per-stem `diag(A_w)` when available.
pub fn writeback_afars_z_head_to_settings(
    wire: &ControlBusAfarsV5Wire,
    tier: Tier,
    absorbed_z_head: &[f64; AFARS_Z_HEAD_DIM],
    per_setting_diag_a: &[(u16, [f32; AFARS_Z_HEAD_DIM])],
    settings: &mut [PerSettingSolveResult],
) {
    let zero_lfo = [0.0_f32; 8];
    let zero_env = [0.0_f32; 4];
    let tier_idx = tier.index();
    let diag_map: BTreeMap<u16, [f32; AFARS_Z_HEAD_DIM]> =
        per_setting_diag_a.iter().copied().collect();

    for s in settings {
        let (_, z_wire) = eval_afars_wire_point_f32(
            wire,
            tier_idx,
            &s.switch_opts,
            &s.u_norm,
            &zero_lfo,
            &zero_env,
        );
        for m in 0..AFARS_Z_HEAD_DIM {
            let shifted = f64::from(z_wire[m]) + absorbed_z_head[m];
            s.z_head_hat_per_strip[0][m] = if shifted.is_finite() {
                shifted as f32
            } else {
                0.0
            };
        }
        if let Some(&diag) = diag_map.get(&s.stem_index) {
            for m in 0..AFARS_Z_HEAD_DIM {
                if diag[m].is_finite() && diag[m] > 0.0 {
                    s.z_head_prec[0][m] = diag[m].max(1.0e-4);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use dnam_kernels::SONA_V5_MAX_STRIPS;
    use dnam_vm::bin::{AfarsTargetId, AfarsTargetKind};

    use super::basis::symv_8x8_uplo;
    use super::*;

    fn mk_spd_gram_8(scale: f64) -> [f64; PACKED_UPLO_8] {
        // Mirror PiSSA-DoRA geometry: Head 0 (radial) is G_0-orthogonal to directional Heads 1..7,
        // while directional Heads 1..7 share realistic cross-head audio correlation.
        let mut g = [0.0_f64; PACKED_UPLO_8];
        for c in 0..AFARS_Z_HEAD_DIM {
            for r in 0..=c {
                g[uplo_u_index(r, c)] = if r == c {
                    scale * (1.0 + 0.15 * (c as f64))
                } else if r == 0 {
                    0.0
                } else {
                    scale * 0.25_f64.powi((c - r) as i32)
                };
            }
        }
        g
    }

    #[test]
    fn test_kronecker_pcg_deconvolves_sweep_blocks_pins_anchor_and_gates_head0_under_1ms() {
        let mut model = SonaV5ModelF64::new(48_000.0);
        model.strips[0].w_ro_lr[0][16] = 1.0;
        model.strips[0].w_ro_head[0][0][16] = 1.0;

        let mut meta = AfarsControlMeta {
            num_controls: 1,
            ..AfarsControlMeta::default()
        };
        meta.default_u_norm[0] = 0.0;

        let mut wire = ControlBusAfarsV5Wire::active_empty();
        wire.hdr.num_targets = 1;
        wire.target_ids[0] = U16::new(
            AfarsTargetId::encode(AfarsTargetKind::StripLog2Gain { strip: 0 })
                .unwrap()
                .0,
        );
        wire.recompute_tier_target_ends().unwrap();
        wire.hdr.num_curves_1d = 1;
        wire.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
            0,
            &[-1.0, -0.5, 0.0, 0.5, 1.0],
            2,
            &[1.0, 1.0, 1.0, 1.0],
            None,
            0,
            0,
        )
        .unwrap();

        let gram = mk_spd_gram_8(4.0);
        let mut blocks = Vec::new();
        for i in 0..21 {
            let u0 = -1.0_f32 + 0.1 * (i as f32);
            let mut u = [0.0_f32; 16];
            u[0] = u0;
            let mut z_true = [0.0_f64; AFARS_Z_HEAD_DIM];
            z_true[0] = 0.5 * f64::from(u0); // blocked by -12 dB radial gate
            z_true[1] = 1.2 * f64::from(u0);
            z_true[2] = -0.8 * f64::from(u0 * u0) * f64::from(u0).signum();
            let rhs = symv_8x8_uplo(&gram, &z_true);
            let e0: f64 = rhs.iter().zip(&z_true).map(|(&r, &z)| r * z).sum();
            blocks.push(KroneckerAudioBlock {
                stem_index: (i % 5) as u16,
                switch_opts: [0; 16],
                u_norm: u,
                gram_uplo: gram,
                rhs,
                base_residual_energy: e0.max(1.0e-6),
                target_energy: 4.0,
                rel_rms_db: Some(0.0),
                weight: 1.0,
            });
        }

        let cfg = KroneckerZHeadPolishConfig {
            tier: Tier::Lite,
            pcg_sweeps: 5,
            enable_radial_gate: true,
            ..KroneckerZHeadPolishConfig::default()
        };
        let rep =
            polish_afars_z_head_kronecker_from_blocks(&model, &mut wire, &meta, &blocks, &cfg)
                .unwrap();
        assert!(rep.accepted);
        assert!(rep.bibo_report.vm_report.is_bibo_safe);
        assert!(rep.uatt_after < 0.15 * rep.uatt_before);
        assert_eq!(rep.head0_gated_blocks, blocks.len());
        assert!(rep.peak_block_bytes <= MAX_KRONECKER_BLOCK_STORAGE_BYTES);

        for m in 0..AFARS_Z_HEAD_DIM {
            assert_eq!(wire.curve1d_z_head_fp16[0][2][m].get(), 0);
        }
        for k in 0..AFARS_MAX_KNOTS {
            assert_eq!(wire.curve1d_z_head_fp16[0][k][0].get(), 0);
        }
        let (_, z_hi) = eval_afars_wire_point_f32(
            &wire,
            0,
            &[0; 16],
            &[
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            &[0.0; 8],
            &[0.0; 4],
        );
        assert!((z_hi[1] - 1.2).abs() < 0.05, "Head 1 mismatch: {}", z_hi[1]);
        assert_eq!(z_hi[0], 0.0);

        let mut setting = PerSettingSolveResult {
            stem_index: 1,
            is_reference_pivot: false,
            is_sweep: false,
            is_switch_flip: false,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: [
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            uatt_loss: 0.01,
            target_ids: vec![AfarsTargetId(wire.target_ids[0].get())],
            theta_hat_delta: vec![0.0],
            z_head_hat_per_strip: [[0.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
            z_head_prec: [[1.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
            hess_diag: vec![1.0],
            pullback_b_rows: Vec::new(),
        };
        let absorbed = [0.25, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        writeback_afars_z_head_to_settings(
            &wire,
            Tier::Lite,
            &absorbed,
            &rep.per_setting_diag_a,
            core::slice::from_mut(&mut setting),
        );
        assert!((f64::from(setting.z_head_hat_per_strip[0][0]) - 0.25).abs() < 1.0e-6);
        assert!(
            (f64::from(setting.z_head_hat_per_strip[0][1]) - (f64::from(z_hi[1]) - 0.1)).abs()
                < 1.0e-5
        );
        assert!(setting.z_head_prec[0][1] > 0.5);
    }
}
