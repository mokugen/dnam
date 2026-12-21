//! `SO(7)` SpinQuant Cayley-Hadamard incoherence gauge rotation and dual-factor `fp16` Babai
//! Nearest-Plane wire quantization for `Strip 0..8` `w_ro_head[1..8]` and `AFARS` `*_z_head_fp16`
//! (`ADR-0030`, `REQ-5.6`, `REQ-8.5`, `ref[train.pipeline.control-projection-fit]`).
//!
//! Rotates directional readout subspaces `Heads 1..8` via a `21`-parameter Hadamard-initialized
//! Cayley special-orthogonal matrix `Q* in SO(7)` (`z_head[1..8] <- Q* z_head[1..8]`,
//! `w_ro_head[1..8] <- Q* w_ro_head[1..8]`), keeping `Head 0` strictly `0-ULP` pinned at `1.0` so
//! `-12 dB` radial `DoRA` gating and exact `z_head[0] = -1.0` linear mute remain invariant, and
//! composing cleanly inside `SO(8)` with downstream buyer watermark rotations.

mod cayley;

use dnam_kernels::{SONA_V5_FEATURES_PER_STRIP, SONA_V5_MAX_STRIPS};
use dnam_vm::Tier;
use dnam_vm::bin::{
    AFARS_CURVE1D_Z_HEAD_COUNT, AFARS_DYN_CHANNELS, AFARS_MAX_CLIQUES, AFARS_MAX_KNOTS,
    AFARS_MAX_SW_ROWS, AFARS_Z_HEAD_DIM, ControlBusAfarsV5Wire,
};
use dnam_vm::math::{f32_to_fp16, fp16_to_f32};
use zerocopy::byteorder::little_endian::U16;

use crate::control::afars_bibo::{
    AfarsBiboProjectionReport, build_afars_physical_bases_from_model,
    project_afars_wire_bibo_in_place,
};
use crate::error::TrainError;
use crate::linalg::cholesky::symv_uplo_u;
use crate::solver::model::{SonaV5ModelF64, SonaV5StripF64};
use crate::solver::varpro::{babai_nearest_plane_uplo_u_fp16_pinned, quantize_wire_fp16};
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::super::assemble::de_boor::enforce_warped_fritsch_carlson_slopes_f32;
use super::super::assemble::spline_1d::compute_fritsch_carlson_slopes;
use super::super::homotopy::PerSettingSolveResult;
use super::super::stem::AfarsControlMeta;
use super::pissa_dora::{
    PISSA_DORA_MAX_HEAD_ABS, quantize_strip_w_ro_head_babai_fp16, regularize_metric_gram_28,
};

use cayley::matvec_7;
pub use cayley::{
    DEFAULT_SPINQUANT_CAYLEY_ITERS, SPINQUANT_CAYLEY_PARAMS, SPINQUANT_SO7_DIM,
    SpinQuantRotationResult, build_so7_hadamard_init, cayley_so7_from_params, cayley_so7_from_skew,
    optimize_so7_spinquant_rotation, so7_determinant, so7_identity, so7_orthogonality_error,
};

/// Configuration for `SO(7)` SpinQuant Cayley-Hadamard incoherence rotation + dual-`fp16` Babai.
#[derive(Clone, Copy, Debug)]
pub struct SpinQuantGaugeConfig {
    /// Active compilation tier for `< 1.5 us` Bernstein BIBO certification.
    pub tier: Tier,
    /// Pin `Head 0` strictly `0-ULP` untouched (`true`, preserves `-12 dB` DoRA & linear mute).
    pub pin_head0: bool,
    /// Maximum Cayley Riemannian descent iterations (`24`, `< 0.15 ms`).
    pub cayley_iters: usize,
    /// Apply curvature-ordered `fp16` Babai Nearest-Plane to BOTH `w_ro_head[1..8]` and `*_z_head_fp16`.
    pub enable_dual_babai: bool,
    /// Minimum readout product `fp16` SNR gain in dB required to accept the rotated gauge (`0.0`).
    pub min_snr_gain_db: f64,
}

impl Default for SpinQuantGaugeConfig {
    fn default() -> Self {
        Self {
            tier: Tier::Ultra,
            pin_head0: true,
            cayley_iters: DEFAULT_SPINQUANT_CAYLEY_ITERS,
            enable_dual_babai: true,
            min_snr_gain_db: 0.0,
        }
    }
}

/// Diagnostic summary returned by [`apply_so7_spinquant_gauge_and_dual_babai`].
#[derive(Clone, Debug)]
pub struct SpinQuantGaugeReport {
    /// True when the `SO(7)` rotation + dual-`fp16` Babai cleared BIBO and improved/held SNR.
    pub accepted: bool,
    /// Baseline `fp16` RNE directional readout product SNR in dB (`Q = I_7`).
    pub snr_before_db: f64,
    /// Post-SpinQuant + dual-`fp16` Babai directional readout product SNR in dB (`Q = Q*`).
    pub snr_after_db: f64,
    /// Net directional readout product `fp16` SNR gain (`snr_after_db - snr_before_db`, dB).
    pub snr_gain_db: f64,
    /// Optimized `SO(7)` rotation details (`Q*`, `21` Cayley params, orthogonality, `det`).
    pub rotation: SpinQuantRotationResult,
    /// Authoritative `< 1.5 us` Bernstein BIBO certification report.
    pub bibo_report: AfarsBiboProjectionReport,
}

/// Collects all directional `z_head[1..8]` vectors from `wire` (`sw`, `curves_1d[0..16]`, `cliques`, `dyn`).
fn collect_wire_directional_z_vectors(
    wire: &ControlBusAfarsV5Wire,
) -> Vec<[f64; SPINQUANT_SO7_DIM]> {
    let mut out = Vec::new();
    let mut push_if_nonzero = |row: &[U16; AFARS_Z_HEAD_DIM]| {
        let mut z = [0.0_f64; SPINQUANT_SO7_DIM];
        let mut norm_sq = 0.0_f64;
        for i in 0..SPINQUANT_SO7_DIM {
            let v = f64::from(fp16_to_f32(row[1 + i].get()));
            z[i] = v;
            norm_sq += v * v;
        }
        if norm_sq > 1.0e-12 {
            out.push(z);
        }
    };

    let n_sw = usize::from(wire.hdr.num_sw_rows).min(AFARS_MAX_SW_ROWS);
    for r in 0..n_sw {
        push_if_nonzero(&wire.sw_z_head_fp16[r]);
    }
    let n_c = usize::from(wire.hdr.num_curves_1d).min(AFARS_CURVE1D_Z_HEAD_COUNT);
    for c in 0..n_c {
        let n_k = usize::from(wire.curves_1d[c].num_knots).min(AFARS_MAX_KNOTS);
        let anc = usize::from(wire.curves_1d[c].anchor_idx).min(n_k.saturating_sub(1));
        for k in 0..n_k {
            if k != anc {
                push_if_nonzero(&wire.curve1d_z_head_fp16[c][k]);
            }
        }
    }
    let n_cl = usize::from(wire.hdr.num_cliques).min(AFARS_MAX_CLIQUES);
    for cl in 0..n_cl {
        let arity = usize::from(wire.cliques[cl].arity);
        if (2..=3).contains(&arity) {
            let n_oct = 1_usize << arity;
            for oct in 0..n_oct {
                push_if_nonzero(&wire.clique_z_head_fp16[cl][oct]);
            }
        }
    }
    for ch in 0..AFARS_DYN_CHANNELS {
        push_if_nonzero(&wire.dyn_z_head_fp16[ch]);
    }
    out
}

struct SpinQuantScatter {
    s_z: [[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM],
    s_w: [[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM],
    w_cols: [[f64; 56]; SPINQUANT_SO7_DIM],
}

/// Builds the `7 x 7` directional `z_head` scatter `S_z` and combined readout Gram `S_{W,eff}`
/// (`W G_0 W^T + W diag(G_0) W^T`) governing bilinear `fp16` quantization variance.
fn build_spinquant_scatter_matrices(
    strip0: &SonaV5StripF64,
    z_vecs: &[[f64; SPINQUANT_SO7_DIM]],
    g_l: &[f64],
    g_r: &[f64],
    is_stereo: bool,
) -> SpinQuantScatter {
    let mut s_z = [[0.0_f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM];
    for z in z_vecs {
        for i in 0..SPINQUANT_SO7_DIM {
            for j in 0..SPINQUANT_SO7_DIM {
                s_z[i][j] += z[i] * z[j];
            }
        }
    }

    let mut w_cols = [[0.0_f64; 56]; SPINQUANT_SO7_DIM];
    for k in 0..SPINQUANT_SO7_DIM {
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            w_cols[k][f] = strip0.w_ro_head[1 + k][0][f];
            w_cols[k][SONA_V5_FEATURES_PER_STRIP + f] = if is_stereo {
                strip0.w_ro_head[1 + k][1][f]
            } else {
                strip0.w_ro_head[1 + k][0][f]
            };
        }
    }

    let mut s_w = [[0.0_f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM];
    let dim = SONA_V5_FEATURES_PER_STRIP;
    for i in 0..SPINQUANT_SO7_DIM {
        let g_wi_l = symv_uplo_u(dim, g_l, &strip0.w_ro_head[1 + i][0]);
        let g_wi_r = if is_stereo {
            symv_uplo_u(dim, g_r, &strip0.w_ro_head[1 + i][1])
        } else {
            Vec::new()
        };
        for j in i..SPINQUANT_SO7_DIM {
            let mut dot_full: f64 = strip0.w_ro_head[1 + j][0]
                .iter()
                .zip(&g_wi_l)
                .map(|(&a, &b)| a * b)
                .sum();
            let mut dot_diag = 0.0_f64;
            for f in 0..dim {
                dot_diag += g_l[uplo_u_index(f, f)]
                    * strip0.w_ro_head[1 + i][0][f]
                    * strip0.w_ro_head[1 + j][0][f];
            }
            if is_stereo {
                dot_full += strip0.w_ro_head[1 + j][1]
                    .iter()
                    .zip(&g_wi_r)
                    .map(|(&a, &b)| a * b)
                    .sum::<f64>();
                for f in 0..dim {
                    dot_diag += g_r[uplo_u_index(f, f)]
                        * strip0.w_ro_head[1 + i][1][f]
                        * strip0.w_ro_head[1 + j][1][f];
                }
            }
            let val = dot_full + dot_diag;
            s_w[i][j] = val;
            s_w[j][i] = val;
        }
    }
    SpinQuantScatter { s_z, s_w, w_cols }
}

/// Evaluates directional readout product `fp16` SNR (dB) under `\tilde{G}_0` between exact `f64`
/// reference `(w_ref, z_ref)` and quantized `(w_quant, z_quant)` across all directional rows.
#[must_use]
pub fn eval_directional_readout_product_snr_db(
    w_ref: &[[[f64; SONA_V5_FEATURES_PER_STRIP]; 2]; SPINQUANT_SO7_DIM],
    z_ref: &[[f64; SPINQUANT_SO7_DIM]],
    w_quant: &[[[f64; SONA_V5_FEATURES_PER_STRIP]; 2]; SPINQUANT_SO7_DIM],
    z_quant: &[[f64; SPINQUANT_SO7_DIM]],
    g_l: &[f64],
    g_r: &[f64],
    is_stereo: bool,
) -> f64 {
    let dim = SONA_V5_FEATURES_PER_STRIP;
    let n = z_ref.len().min(z_quant.len());
    if n == 0 {
        return 0.0;
    }
    let mut sig_e = 0.0_f64;
    let mut err_e = 0.0_f64;
    for idx in 0..n {
        let mut ref_l = [0.0_f64; SONA_V5_FEATURES_PER_STRIP];
        let mut ref_r = [0.0_f64; SONA_V5_FEATURES_PER_STRIP];
        let mut err_l = [0.0_f64; SONA_V5_FEATURES_PER_STRIP];
        let mut err_r = [0.0_f64; SONA_V5_FEATURES_PER_STRIP];
        for k in 0..SPINQUANT_SO7_DIM {
            let zr = z_ref[idx][k];
            let zq = z_quant[idx][k];
            for f in 0..dim {
                let rl = zr * w_ref[k][0][f];
                ref_l[f] += rl;
                err_l[f] += zq * w_quant[k][0][f] - rl;
                if is_stereo {
                    let rr = zr * w_ref[k][1][f];
                    ref_r[f] += rr;
                    err_r[f] += zq * w_quant[k][1][f] - rr;
                }
            }
        }
        let g_ref_l = symv_uplo_u(dim, g_l, &ref_l);
        let g_err_l = symv_uplo_u(dim, g_l, &err_l);
        sig_e += ref_l
            .iter()
            .zip(&g_ref_l)
            .map(|(&a, &b)| a * b)
            .sum::<f64>()
            .max(0.0);
        err_e += err_l
            .iter()
            .zip(&g_err_l)
            .map(|(&a, &b)| a * b)
            .sum::<f64>()
            .max(0.0);
        if is_stereo {
            let g_ref_r = symv_uplo_u(dim, g_r, &ref_r);
            let g_err_r = symv_uplo_u(dim, g_r, &err_r);
            sig_e += ref_r
                .iter()
                .zip(&g_ref_r)
                .map(|(&a, &b)| a * b)
                .sum::<f64>()
                .max(0.0);
            err_e += err_r
                .iter()
                .zip(&g_err_r)
                .map(|(&a, &b)| a * b)
                .sum::<f64>()
                .max(0.0);
        }
    }
    if sig_e <= 1.0e-24 {
        return 0.0;
    }
    10.0 * (sig_e / err_e.max(1.0e-30)).log10()
}

/// Builds the `8 x 8` `uplo='U'` head readout Gram `G_z[k1, k2] = w_ro_head[k1]^T \tilde{G}_0 w_ro_head[k2]`
/// (with Head `0` decoupled to unit diagonal since Head `0` is pinned `0-ULP`).
fn build_rotated_z_head_gram_8(
    strip0: &SonaV5StripF64,
    g_l: &[f64],
    g_r: &[f64],
    is_stereo: bool,
) -> Vec<f64> {
    let dim = SONA_V5_FEATURES_PER_STRIP;
    let mut gz = vec![0.0_f64; uplo_u_packed_len(AFARS_Z_HEAD_DIM)];
    gz[uplo_u_index(0, 0)] = 1.0;
    for i in 1..AFARS_Z_HEAD_DIM {
        let g_wi_l = symv_uplo_u(dim, g_l, &strip0.w_ro_head[i][0]);
        let g_wi_r = if is_stereo {
            symv_uplo_u(dim, g_r, &strip0.w_ro_head[i][1])
        } else {
            Vec::new()
        };
        for j in i..AFARS_Z_HEAD_DIM {
            let mut dot: f64 = strip0.w_ro_head[j][0]
                .iter()
                .zip(&g_wi_l)
                .map(|(&a, &b)| a * b)
                .sum();
            if is_stereo {
                dot += strip0.w_ro_head[j][1]
                    .iter()
                    .zip(&g_wi_r)
                    .map(|(&a, &b)| a * b)
                    .sum::<f64>();
            }
            gz[uplo_u_index(i, j)] = dot;
        }
    }
    gz
}

/// Rotates `w_ro_head[1..8] <- Q * w_ro_head[1..8]` on every strip (`Head 0` strictly `0-ULP`).
fn rotate_all_strips_w_ro_head(
    model: &mut SonaV5ModelF64,
    q: &[[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM],
) {
    for strip in &mut model.strips[..SONA_V5_MAX_STRIPS] {
        for ch in 0..2 {
            for f in 0..SONA_V5_FEATURES_PER_STRIP {
                let mut v = [0.0_f64; SPINQUANT_SO7_DIM];
                for k in 0..SPINQUANT_SO7_DIM {
                    v[k] = strip.w_ro_head[1 + k][ch][f];
                }
                let rv = matvec_7(q, &v);
                for k in 0..SPINQUANT_SO7_DIM {
                    strip.w_ro_head[1 + k][ch][f] = rv[k];
                }
            }
        }
    }
}

/// Rotates one `8`-element `z_head` row (`Head 0` strictly `0-ULP` pinned) and quantizes
/// `z[1..8]` via `fp16` Babai Nearest-Plane (when enabled) or `fp16` RNE.
fn rotate_and_quantize_z_row(
    row: &mut [U16; AFARS_Z_HEAD_DIM],
    q: &[[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM],
    z_gram_8: &[f64],
    enable_babai: bool,
) -> Option<[f64; SPINQUANT_SO7_DIM]> {
    let mut z_orig = [0.0_f64; SPINQUANT_SO7_DIM];
    let mut norm_sq = 0.0_f64;
    for i in 0..SPINQUANT_SO7_DIM {
        let v = f64::from(fp16_to_f32(row[1 + i].get()));
        z_orig[i] = v;
        norm_sq += v * v;
    }
    if norm_sq <= 1.0e-12 {
        return None;
    }
    let z_rot = matvec_7(q, &z_orig);
    let mut full8 = [0.0_f64; AFARS_Z_HEAD_DIM];
    full8[0] = f64::from(fp16_to_f32(row[0].get()));
    full8[1..AFARS_Z_HEAD_DIM].copy_from_slice(&z_rot);

    let q8 = if enable_babai {
        let mut pinned = [false; AFARS_Z_HEAD_DIM];
        pinned[0] = true; // Head 0 strictly 0-ULP pinned!
        babai_nearest_plane_uplo_u_fp16_pinned(z_gram_8, &full8, &pinned).unwrap_or_else(|_| {
            full8
                .iter()
                .enumerate()
                .map(|(i, &v)| if i == 0 { v } else { quantize_wire_fp16(v) })
                .collect()
        })
    } else {
        full8
            .iter()
            .enumerate()
            .map(|(i, &v)| if i == 0 { v } else { quantize_wire_fp16(v) })
            .collect()
    };

    // Leave `row[0]` strictly untouched at `0-ULP`!
    let mut out7 = [0.0_f64; SPINQUANT_SO7_DIM];
    for i in 0..SPINQUANT_SO7_DIM {
        let bits = f32_to_fp16(q8[1 + i] as f32);
        row[1 + i] = U16::new(bits);
        out7[i] = f64::from(fp16_to_f32(bits));
    }
    Some(out7)
}

/// Applies a `21`-parameter Hadamard-initialized `SO(7)` SpinQuant incoherence gauge rotation and
/// dual-factor `fp16` Babai Nearest-Plane quantization over directional readout `Heads 1..8`
/// (`model.strips[*].w_ro_head[1..8]`, `wire.{sw,curve1d[0..16],clique,dyn}_z_head_fp16`, and
/// optional `settings` / `absorbed_z_head`), strictly pinning `Head 0` and `y[anchor_idx] === 0.0`
/// at `0-ULP` and certifying via `< 1.5 us` Bernstein BIBO (`ADR-0030`, `REQ-5.6`, `REQ-8.5`).
#[allow(clippy::too_many_arguments)]
pub fn apply_so7_spinquant_gauge_and_dual_babai(
    model: &mut SonaV5ModelF64,
    wire: &mut ControlBusAfarsV5Wire,
    gram_l_raw: &[f64],
    gram_r_raw: Option<&[f64]>,
    is_stereo: bool,
    meta: &AfarsControlMeta,
    cfg: &SpinQuantGaugeConfig,
    mut settings: Option<&mut [PerSettingSolveResult]>,
    mut absorbed_z_head: Option<&mut [f64; AFARS_Z_HEAD_DIM]>,
) -> Result<SpinQuantGaugeReport, TrainError> {
    let (g_l, _) = regularize_metric_gram_28(gram_l_raw);
    let g_r = if is_stereo {
        gram_r_raw
            .map(|gr| regularize_metric_gram_28(gr).0)
            .unwrap_or_else(|| g_l.clone())
    } else {
        g_l.clone()
    };
    let bases = build_afars_physical_bases_from_model(model);
    let min_tau = if model.is_temporal_crossbar_coupled() {
        crate::control::stability::MIN_DELAY_CROSSBAR_SAMP as f32
    } else {
        crate::control::stability::MIN_DELAY_STANDALONE_SAMP as f32
    };

    let z_ref = collect_wire_directional_z_vectors(wire);
    if z_ref.is_empty() {
        let bibo_report = project_afars_wire_bibo_in_place(
            wire,
            &meta.descriptors,
            cfg.tier,
            min_tau,
            Some(&bases),
        )?;
        return Ok(SpinQuantGaugeReport {
            accepted: false,
            snr_before_db: 0.0,
            snr_after_db: 0.0,
            snr_gain_db: 0.0,
            rotation: SpinQuantRotationResult {
                q: so7_identity(),
                cayley_params: [0.0; SPINQUANT_CAYLEY_PARAMS],
                obj_identity: 0.0,
                obj_hadamard: 0.0,
                obj_final: 0.0,
                ortho_err: 0.0,
                det: 1.0,
                steps_accepted: 0,
            },
            bibo_report,
        });
    }

    let mut w_ref = [[[0.0_f64; SONA_V5_FEATURES_PER_STRIP]; 2]; SPINQUANT_SO7_DIM];
    let mut w_rne = [[[0.0_f64; SONA_V5_FEATURES_PER_STRIP]; 2]; SPINQUANT_SO7_DIM];
    for k in 0..SPINQUANT_SO7_DIM {
        for ch in 0..2 {
            for f in 0..SONA_V5_FEATURES_PER_STRIP {
                let v = model.strips[0].w_ro_head[1 + k][ch][f];
                w_ref[k][ch][f] = v;
                w_rne[k][ch][f] = quantize_wire_fp16(v);
            }
        }
    }
    let z_rne: Vec<[f64; SPINQUANT_SO7_DIM]> = z_ref
        .iter()
        .map(|z| {
            let mut out = [0.0_f64; SPINQUANT_SO7_DIM];
            for i in 0..SPINQUANT_SO7_DIM {
                out[i] = quantize_wire_fp16(z[i]);
            }
            out
        })
        .collect();
    let snr_before_db = eval_directional_readout_product_snr_db(
        &w_ref, &z_ref, &w_rne, &z_rne, &g_l, &g_r, is_stereo,
    );

    // Optimize `Q* in SO(7)` over `(S_z, S_{W,eff})`.
    let scatter = build_spinquant_scatter_matrices(&model.strips[0], &z_ref, &g_l, &g_r, is_stereo);
    let rotation = optimize_so7_spinquant_rotation(
        &scatter.s_z,
        &scatter.s_w,
        Some(&scatter.w_cols),
        PISSA_DORA_MAX_HEAD_ABS,
        cfg.cayley_iters,
    );

    // Apply `Q*` to candidate model + wire and quantize BOTH factors via `fp16` Babai.
    let mut cand_model = model.clone();
    rotate_all_strips_w_ro_head(&mut cand_model, &rotation.q);
    if cfg.enable_dual_babai {
        quantize_strip_w_ro_head_babai_fp16(
            &mut cand_model.strips[0],
            gram_l_raw,
            gram_r_raw,
            is_stereo,
            cfg.pin_head0,
        )?;
    } else {
        for k in 1..AFARS_Z_HEAD_DIM {
            for ch in 0..2 {
                for f in 0..SONA_V5_FEATURES_PER_STRIP {
                    cand_model.strips[0].w_ro_head[k][ch][f] =
                        quantize_wire_fp16(cand_model.strips[0].w_ro_head[k][ch][f]);
                }
            }
        }
    }

    let z_gram_8 = build_rotated_z_head_gram_8(&cand_model.strips[0], &g_l, &g_r, is_stereo);
    let mut cand_wire = Box::new(*wire);
    let mut z_after = Vec::with_capacity(z_ref.len());

    let n_sw = usize::from(cand_wire.hdr.num_sw_rows).min(AFARS_MAX_SW_ROWS);
    for r in 0..n_sw {
        if let Some(z7) = rotate_and_quantize_z_row(
            &mut cand_wire.sw_z_head_fp16[r],
            &rotation.q,
            &z_gram_8,
            cfg.enable_dual_babai,
        ) {
            z_after.push(z7);
        }
    }
    let n_c = usize::from(cand_wire.hdr.num_curves_1d).min(AFARS_CURVE1D_Z_HEAD_COUNT);
    for c in 0..n_c {
        let ch = cand_wire.curves_1d[c];
        let n_k = usize::from(ch.num_knots).min(AFARS_MAX_KNOTS);
        if n_k < 2 {
            continue;
        }
        let anc = usize::from(ch.anchor_idx).min(n_k - 1);
        for k in 0..n_k {
            if k == anc {
                // Anchor knot strictly `0-ULP` zero across all 8 heads.
                cand_wire.curve1d_z_head_fp16[c][k] = [U16::new(0); AFARS_Z_HEAD_DIM];
                continue;
            }
            if let Some(z7) = rotate_and_quantize_z_row(
                &mut cand_wire.curve1d_z_head_fp16[c][k],
                &rotation.q,
                &z_gram_8,
                cfg.enable_dual_babai,
            ) {
                z_after.push(z7);
            }
        }
        // Recompute warped Fritsch–Carlson slopes for directional Heads `1..8` ONLY (leave Head `0`
        // values and slopes untouched at `0-ULP`!).
        let knots = ch.knots_norm.map(|k| k.get());
        let pade_w = ch.pade_w_fp16.map(|b| fp16_to_f32(b.get()));
        for mode in 1..AFARS_Z_HEAD_DIM {
            let mut y = [0.0_f32; AFARS_MAX_KNOTS];
            for k in 0..n_k {
                y[k] = if k == anc {
                    0.0
                } else {
                    fp16_to_f32(cand_wire.curve1d_z_head_fp16[c][k][mode].get())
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
                cand_wire.curve1d_z_head_fp16[c][AFARS_MAX_KNOTS + k][mode] =
                    U16::new(f32_to_fp16(s[k]));
            }
        }
    }
    let n_cl = usize::from(cand_wire.hdr.num_cliques).min(AFARS_MAX_CLIQUES);
    for cl in 0..n_cl {
        let arity = usize::from(cand_wire.cliques[cl].arity);
        if (2..=3).contains(&arity) {
            let n_oct = 1_usize << arity;
            for oct in 0..n_oct {
                if let Some(z7) = rotate_and_quantize_z_row(
                    &mut cand_wire.clique_z_head_fp16[cl][oct],
                    &rotation.q,
                    &z_gram_8,
                    cfg.enable_dual_babai,
                ) {
                    z_after.push(z7);
                }
            }
        }
    }
    for ch in 0..AFARS_DYN_CHANNELS {
        if let Some(z7) = rotate_and_quantize_z_row(
            &mut cand_wire.dyn_z_head_fp16[ch],
            &rotation.q,
            &z_gram_8,
            cfg.enable_dual_babai,
        ) {
            z_after.push(z7);
        }
    }

    let bibo_cand = project_afars_wire_bibo_in_place(
        &mut cand_wire,
        &meta.descriptors,
        cfg.tier,
        min_tau,
        Some(&bases),
    )?;
    let mut w_after = [[[0.0_f64; SONA_V5_FEATURES_PER_STRIP]; 2]; SPINQUANT_SO7_DIM];
    for k in 0..SPINQUANT_SO7_DIM {
        for ch in 0..2 {
            for f in 0..SONA_V5_FEATURES_PER_STRIP {
                w_after[k][ch][f] =
                    quantize_wire_fp16(cand_model.strips[0].w_ro_head[1 + k][ch][f]);
            }
        }
    }
    let z_after_final = collect_wire_directional_z_vectors(&cand_wire);
    let eval_z_after = if z_after_final.len() == z_ref.len() {
        &z_after_final
    } else {
        &z_after
    };
    let snr_after_db = eval_directional_readout_product_snr_db(
        &w_ref,
        &z_ref,
        &w_after,
        eval_z_after,
        &g_l,
        &g_r,
        is_stereo,
    );
    let snr_gain_db = snr_after_db - snr_before_db;

    let accepted = bibo_cand.vm_report.is_bibo_safe && snr_gain_db >= cfg.min_snr_gain_db;
    if accepted {
        *model = cand_model;
        *wire = *cand_wire;
        *model.control_bus = *wire;
        if let Some(ref mut set_list) = settings {
            for s in set_list.iter_mut() {
                for strip_z in &mut s.z_head_hat_per_strip[..SONA_V5_MAX_STRIPS] {
                    let mut v = [0.0_f64; SPINQUANT_SO7_DIM];
                    for i in 0..SPINQUANT_SO7_DIM {
                        v[i] = f64::from(strip_z[1 + i]);
                    }
                    let rv = matvec_7(&rotation.q, &v);
                    for i in 0..SPINQUANT_SO7_DIM {
                        strip_z[1 + i] = rv[i] as f32;
                    }
                }
            }
        }
        if let Some(ref mut abs_z) = absorbed_z_head {
            let mut v = [0.0_f64; SPINQUANT_SO7_DIM];
            v.copy_from_slice(&abs_z[1..AFARS_Z_HEAD_DIM]);
            let rv = matvec_7(&rotation.q, &v);
            abs_z[1..AFARS_Z_HEAD_DIM].copy_from_slice(&rv);
        }
        Ok(SpinQuantGaugeReport {
            accepted: true,
            snr_before_db,
            snr_after_db,
            snr_gain_db,
            rotation,
            bibo_report: bibo_cand,
        })
    } else {
        let bibo_orig = project_afars_wire_bibo_in_place(
            wire,
            &meta.descriptors,
            cfg.tier,
            min_tau,
            Some(&bases),
        )?;
        Ok(SpinQuantGaugeReport {
            accepted: false,
            snr_before_db,
            snr_after_db: snr_before_db,
            snr_gain_db: 0.0,
            rotation,
            bibo_report: bibo_orig,
        })
    }
}

#[cfg(test)]
mod tests {
    use dnam_vm::bin::{AfarsTargetId, AfarsTargetKind};

    use super::*;

    #[test]
    fn test_so7_spinquant_boosts_fp16_product_snr_and_pins_head0_and_anchor_0ulp() {
        // Build correlated 28x28 audio Gram and spiky PiSSA readout spectrum concentrated in Head 1.
        let dim = SONA_V5_FEATURES_PER_STRIP;
        let mut g_raw = vec![0.0_f64; uplo_u_packed_len(dim)];
        for c in 0..dim {
            let sc = 0.25 + 1.4 * (((c * 5) % 9) as f64) / 8.0;
            for r in 0..=c {
                let sr = 0.25 + 1.4 * (((r * 5) % 9) as f64) / 8.0;
                let rho = if r == c {
                    1.0
                } else {
                    0.82_f64.powi((c - r) as i32)
                };
                g_raw[uplo_u_index(r, c)] = sc * sr * rho;
            }
        }

        let mut model = SonaV5ModelF64::new(48_000.0);
        // Pin Head 0 = w_base for exact 0-ULP linear mute (`z_head[0] = -1.0`).
        model.strips[0].w_ro_lr[0][16] = 0.773_123_4;
        model.strips[0].w_ro_lr[1][16] = 0.773_123_4;
        model.strips[0].w_ro_head[0] = model.strips[0].w_ro_lr;
        let head0_before = model.strips[0].w_ro_head[0];

        // Spiky directional PiSSA singular spectrum: Head 1 dominates, Heads 2..7 weak.
        for k in 0..SPINQUANT_SO7_DIM {
            let amp = if k == 0 {
                1.85
            } else {
                0.08 * (0.7_f64.powi(k as i32))
            };
            for f in 0..dim {
                let v = amp * (((k + 1) * (f + 3)) as f64 * 0.417).sin();
                model.strips[0].w_ro_head[1 + k][0][f] = v;
                model.strips[0].w_ro_head[1 + k][1][f] = v;
            }
        }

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
        // Set linear-mute Head 0 (`-1.0`) at `k = 0` plus spiky Head-1 directional curve knots.
        wire.curve1d_z_head_fp16[0][0][0] = U16::new(f32_to_fp16(-1.0));
        let head0_curve_before: Vec<u16> = (0..10)
            .map(|r| wire.curve1d_z_head_fp16[0][r][0].get())
            .collect();
        for &(k, z1, z2) in &[
            (0_usize, -2.313_f32, 0.071_f32),
            (1, -1.147, 0.043),
            (3, 1.289, -0.052),
            (4, 2.419, -0.088),
        ] {
            wire.curve1d_z_head_fp16[0][k][1] = U16::new(f32_to_fp16(z1));
            wire.curve1d_z_head_fp16[0][k][2] = U16::new(f32_to_fp16(z2));
        }

        let cfg = SpinQuantGaugeConfig {
            tier: Tier::Lite,
            ..SpinQuantGaugeConfig::default()
        };
        let mut absorbed = [-0.5_f64, 0.4, -0.2, 0.1, 0.0, 0.0, 0.0, 0.0];
        let rep = apply_so7_spinquant_gauge_and_dual_babai(
            &mut model,
            &mut wire,
            &g_raw,
            None,
            false,
            &meta,
            &cfg,
            None,
            Some(&mut absorbed),
        )
        .unwrap();

        assert!(rep.accepted, "SpinQuant rotation must be accepted");
        assert!(rep.bibo_report.vm_report.is_bibo_safe);
        assert!(rep.rotation.ortho_err < 1.0e-13);
        assert!((rep.rotation.det - 1.0).abs() < 1.0e-12);
        assert!(
            rep.snr_gain_db >= 2.5,
            "expected >= +2.5 dB fp16 product SNR gain, got {:.2} dB (before={:.2}, after={:.2})",
            rep.snr_gain_db,
            rep.snr_before_db,
            rep.snr_after_db
        );

        // Verify exact 0-ULP Head-0 invariance across `w_ro_head[0]`, `wire`, and `absorbed[0]`.
        for ch in 0..2 {
            for f in 0..dim {
                assert_eq!(
                    model.strips[0].w_ro_head[0][ch][f].to_bits(),
                    head0_before[ch][f].to_bits()
                );
            }
        }
        for (r, &orig_bits) in head0_curve_before.iter().enumerate() {
            assert_eq!(wire.curve1d_z_head_fp16[0][r][0].get(), orig_bits);
        }
        assert_eq!(absorbed[0].to_bits(), (-0.5_f64).to_bits());
        // Verify exact 0-ULP anchor knot (`k == 2`) across all 8 heads.
        for m in 0..AFARS_Z_HEAD_DIM {
            assert_eq!(wire.curve1d_z_head_fp16[0][2][m].get(), 0);
        }
    }
}
