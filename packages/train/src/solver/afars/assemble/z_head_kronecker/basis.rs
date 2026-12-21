//! Active `z_head` wire basis indexing (`curve_idx < 16`, `y[anchor_idx] === 0.0`) and
//! matrix-free Factored Block-Kronecker Hessian operator (`ADR-0030`, `REQ-5.6`).

use dnam_vm::bin::{
    AFARS_CURVE1D_Z_HEAD_COUNT, AFARS_MAX_CLIQUES, AFARS_MAX_KNOTS, AFARS_MAX_SW_ROWS,
    AFARS_Z_HEAD_DIM, ControlBusAfarsV5Wire,
};
use dnam_vm::control::afars::{afars_mobius_warp_f32, eval_clique_octant};
use dnam_vm::math::fp16_to_f32;

use crate::wide_gram::uplo_u_index;

use super::super::super::homotopy::{RADIAL_GATE_LOCK_DB, RADIAL_GATE_UNLOCK_DB};
use super::super::de_boor::{PADE_WARP_MAX, PADE_WARP_MIN};
use super::{KroneckerAudioBlock, PACKED_UPLO_8};

/// Identifies where one scalar `z_head` basis vector (`[f64; 8]`) maps inside `ControlBusAfarsV5Wire`.
#[derive(Clone, Copy, Debug)]
pub(super) enum BasisSlot {
    SwitchRow { row: usize },
    Curve1DKnot { curve: usize, knot: usize },
    CliqueOctant { clique: usize, octant: usize },
}

/// Precomputed `D_2` stencil connecting 3 consecutive knots of a single 1D curve (`Option<usize>`
/// is `None` for the pinned `anchor_idx` knot whose value is exact `0.0`).
#[derive(Clone, Copy, Debug)]
pub(super) struct CurveD2Triple {
    pub prev: Option<usize>,
    pub mid: Option<usize>,
    pub next: Option<usize>,
}

pub(super) struct ActiveZHeadBasis {
    pub slots: Vec<BasisSlot>,
    pub curve_knot_to_basis: Vec<[Option<usize>; AFARS_MAX_KNOTS]>,
    pub clique_oct_to_basis: Vec<[Option<usize>; 8]>,
    pub d2_triples: Vec<CurveD2Triple>,
}

#[inline]
fn switch_matches(mask: u16, opts: &[u8; 16], sw: &[u8; 16]) -> bool {
    if mask == 0 {
        return false;
    }
    let mut rem = mask;
    while rem != 0 {
        let p = rem.trailing_zeros() as usize;
        rem &= rem - 1;
        if sw[p] != opts[p] {
            return false;
        }
    }
    true
}

#[inline]
fn cond_sw_active(cond_ctrl: u8, cond_mask: u16, sw: &[u8; 16]) -> bool {
    if cond_mask == 0 {
        return true;
    }
    let c = usize::from(cond_ctrl);
    if c >= 16 {
        return false;
    }
    let opt = sw[c];
    opt < 16 && (cond_mask & (1_u16 << opt)) != 0
}

pub(super) fn build_active_z_head_basis(wire: &ControlBusAfarsV5Wire) -> ActiveZHeadBasis {
    let mut slots = Vec::new();
    let n_sw = usize::from(wire.hdr.num_sw_rows).min(AFARS_MAX_SW_ROWS);
    for row in 0..n_sw {
        if wire.sw_rows[row].match_mask.get() != 0 {
            slots.push(BasisSlot::SwitchRow { row });
        }
    }

    // Strictly mask 1D curves to `curve_idx < AFARS_CURVE1D_Z_HEAD_COUNT` (`16`) and skip
    // `anchor_idx` so `y_{p, anchor_idx} === 0.0` at `0-ULP`.
    let n_curves = usize::from(wire.hdr.num_curves_1d).min(AFARS_CURVE1D_Z_HEAD_COUNT);
    let mut curve_knot_to_basis = vec![[None; AFARS_MAX_KNOTS]; n_curves];
    let mut d2_triples = Vec::new();
    for (ci, map) in curve_knot_to_basis.iter_mut().enumerate().take(n_curves) {
        let ch = &wire.curves_1d[ci];
        let n_k = usize::from(ch.num_knots).min(AFARS_MAX_KNOTS);
        if n_k < 2 {
            continue;
        }
        let anc = usize::from(ch.anchor_idx).min(n_k - 1);
        for (k, entry) in map.iter_mut().enumerate().take(n_k) {
            if k == anc {
                continue;
            }
            let b_idx = slots.len();
            slots.push(BasisSlot::Curve1DKnot { curve: ci, knot: k });
            *entry = Some(b_idx);
        }
        for k in 1..(n_k - 1) {
            d2_triples.push(CurveD2Triple {
                prev: map[k - 1],
                mid: map[k],
                next: map[k + 1],
            });
        }
    }

    let n_cliques = usize::from(wire.hdr.num_cliques).min(AFARS_MAX_CLIQUES);
    let mut clique_oct_to_basis = vec![[None; 8]; n_cliques];
    for (cl, map) in clique_oct_to_basis.iter_mut().enumerate().take(n_cliques) {
        let arity = usize::from(wire.cliques[cl].arity);
        if !(2..=3).contains(&arity) {
            continue;
        }
        let n_oct = 1_usize << arity;
        for (oct, entry) in map.iter_mut().enumerate().take(n_oct) {
            let b_idx = slots.len();
            slots.push(BasisSlot::CliqueOctant {
                clique: cl,
                octant: oct,
            });
            *entry = Some(b_idx);
        }
    }

    ActiveZHeadBasis {
        slots,
        curve_knot_to_basis,
        clique_oct_to_basis,
        d2_triples,
    }
}

/// Evaluates the sparse active basis weights `[(basis_idx, phi_val)]` at `(sw, u)`.
pub(super) fn eval_sparse_basis_at(
    wire: &ControlBusAfarsV5Wire,
    basis: &ActiveZHeadBasis,
    sw: &[u8; 16],
    u: &[f32; 16],
) -> Vec<(usize, f64)> {
    let mut out = Vec::with_capacity(16);

    for (b_idx, &slot) in basis.slots.iter().enumerate() {
        if let BasisSlot::SwitchRow { row } = slot {
            let sr = &wire.sw_rows[row];
            if switch_matches(sr.match_mask.get(), &sr.match_opts, sw) {
                out.push((b_idx, 1.0));
            }
        }
    }

    for (ci, map) in basis.curve_knot_to_basis.iter().enumerate() {
        let ch = &wire.curves_1d[ci];
        let n_k = usize::from(ch.num_knots).min(AFARS_MAX_KNOTS);
        if n_k < 2 || !cond_sw_active(ch.cond_sw_ctrl, ch.cond_sw_opt_mask.get(), sw) {
            continue;
        }
        let ctrl = usize::from(ch.ctrl_idx);
        if ctrl >= 16 {
            continue;
        }
        let k0 = ch.knots_norm[0].get();
        let k_last = ch.knots_norm[n_k - 1].get();
        let uc = u[ctrl].clamp(k0, k_last);
        let mut seg = 0_usize;
        while seg + 2 < n_k && uc > ch.knots_norm[seg + 1].get() {
            seg += 1;
        }
        let x0 = ch.knots_norm[seg].get();
        let x1 = ch.knots_norm[seg + 1].get();
        let h = (x1 - x0).max(1.0e-6);
        let t = ((uc - x0) / h).clamp(0.0, 1.0);
        let w = fp16_to_f32(ch.pade_w_fp16[seg].get()).clamp(PADE_WARP_MIN, PADE_WARP_MAX);
        let uw = f64::from(afars_mobius_warp_f32(t, w));
        let w0 = 1.0 - uw;
        let w1 = uw;
        if w0 > 1.0e-9
            && let Some(b0) = map[seg]
        {
            out.push((b0, w0));
        }
        if w1 > 1.0e-9
            && let Some(b1) = map[seg + 1]
        {
            out.push((b1, w1));
        }
    }

    for (cl, map) in basis.clique_oct_to_basis.iter().enumerate() {
        let hdr = &wire.cliques[cl];
        if !cond_sw_active(hdr.cond_sw_ctrl, hdr.cond_sw_opt_mask.get(), sw) {
            continue;
        }
        if let Some((oct, prod)) = eval_clique_octant(hdr, u)
            && prod > 1.0e-9
            && let Some(b_idx) = map[oct]
        {
            out.push((b_idx, f64::from(prod)));
        }
    }
    out
}

pub(super) fn read_initial_z_basis(
    wire: &ControlBusAfarsV5Wire,
    basis: &ActiveZHeadBasis,
) -> Vec<[f64; AFARS_Z_HEAD_DIM]> {
    basis
        .slots
        .iter()
        .map(|&slot| {
            let mut v = [0.0_f64; AFARS_Z_HEAD_DIM];
            match slot {
                BasisSlot::SwitchRow { row } => {
                    for (m, dst) in v.iter_mut().enumerate() {
                        *dst = f64::from(fp16_to_f32(wire.sw_z_head_fp16[row][m].get()));
                    }
                }
                BasisSlot::Curve1DKnot { curve, knot } => {
                    for (m, dst) in v.iter_mut().enumerate() {
                        *dst =
                            f64::from(fp16_to_f32(wire.curve1d_z_head_fp16[curve][knot][m].get()));
                    }
                }
                BasisSlot::CliqueOctant { clique, octant } => {
                    for (m, dst) in v.iter_mut().enumerate() {
                        *dst = f64::from(fp16_to_f32(
                            wire.clique_z_head_fp16[clique][octant][m].get(),
                        ));
                    }
                }
            }
            v
        })
        .collect()
}

#[inline]
pub(super) fn symv_8x8_uplo(gram: &[f64; PACKED_UPLO_8], x: &[f64; AFARS_Z_HEAD_DIM]) -> [f64; 8] {
    let mut y = [0.0_f64; AFARS_Z_HEAD_DIM];
    for c in 0..AFARS_Z_HEAD_DIM {
        let xc = x[c];
        if xc == 0.0 {
            continue;
        }
        let col_off = uplo_u_index(0, c);
        for r in 0..c {
            let a = gram[col_off + r];
            y[r] += a * xc;
            y[c] += a * x[r];
        }
        y[c] += gram[col_off + c] * xc;
    }
    y
}

#[inline]
pub(super) fn radial_head0_gate(rel_rms_db: Option<f64>, active: bool) -> f64 {
    if !active {
        return 1.0;
    }
    let Some(rdb) = rel_rms_db else {
        return 1.0;
    };
    if rdb >= RADIAL_GATE_LOCK_DB {
        0.0
    } else if rdb <= RADIAL_GATE_UNLOCK_DB {
        1.0
    } else {
        ((RADIAL_GATE_LOCK_DB - rdb) / (RADIAL_GATE_LOCK_DB - RADIAL_GATE_UNLOCK_DB))
            .clamp(0.0, 1.0)
    }
}

pub(super) struct KroneckerOperator<'a> {
    pub n_basis: usize,
    pub blocks: &'a [KroneckerAudioBlock],
    pub sparse_phi: &'a [Vec<(usize, f64)>],
    pub head0_gates: &'a [f64],
    pub lock_head0: &'a [bool],
    pub d2_triples: &'a [CurveD2Triple],
    pub ridge_per_basis: &'a [f64],
    pub smooth_mu: f64,
}

impl KroneckerOperator<'_> {
    pub(super) fn apply(&self, x: &[[f64; AFARS_Z_HEAD_DIM]], y: &mut [[f64; AFARS_Z_HEAD_DIM]]) {
        for dst in y.iter_mut() {
            *dst = [0.0_f64; AFARS_Z_HEAD_DIM];
        }

        // Factored Block-Kronecker matvec: Gather -> `8x8` Audio Gram -> Scatter (`O(B)`).
        for (b_idx, blk) in self.blocks.iter().enumerate() {
            let phi_b = &self.sparse_phi[b_idx];
            if phi_b.is_empty() || blk.weight <= 0.0 || !blk.weight.is_finite() {
                continue;
            }
            let mut z_b = [0.0_f64; AFARS_Z_HEAD_DIM];
            for &(m, phi) in phi_b {
                for k in 0..AFARS_Z_HEAD_DIM {
                    z_b[k] += phi * x[m][k];
                }
            }
            let g0 = self.head0_gates[b_idx];
            z_b[0] *= g0;
            let mut q_b = symv_8x8_uplo(&blk.gram_uplo, &z_b);
            q_b[0] *= g0;
            let w = blk.weight;
            for q in &mut q_b {
                *q *= w;
            }
            for &(m, phi) in phi_b {
                for k in 0..AFARS_Z_HEAD_DIM {
                    y[m][k] += phi * q_b[k];
                }
            }
        }

        for m in 0..self.n_basis {
            let r = self.ridge_per_basis[m];
            for k in 0..AFARS_Z_HEAD_DIM {
                y[m][k] += r * x[m][k];
            }
        }
        if self.smooth_mu > 0.0 {
            let mu = self.smooth_mu;
            for tr in self.d2_triples {
                let mut diff = [0.0_f64; AFARS_Z_HEAD_DIM];
                if let Some(p) = tr.prev {
                    for k in 0..AFARS_Z_HEAD_DIM {
                        diff[k] += x[p][k];
                    }
                }
                if let Some(m) = tr.mid {
                    for k in 0..AFARS_Z_HEAD_DIM {
                        diff[k] -= 2.0 * x[m][k];
                    }
                }
                if let Some(n) = tr.next {
                    for k in 0..AFARS_Z_HEAD_DIM {
                        diff[k] += x[n][k];
                    }
                }
                if let Some(p) = tr.prev {
                    for k in 0..AFARS_Z_HEAD_DIM {
                        y[p][k] += mu * diff[k];
                    }
                }
                if let Some(m) = tr.mid {
                    for k in 0..AFARS_Z_HEAD_DIM {
                        y[m][k] -= 2.0 * mu * diff[k];
                    }
                }
                if let Some(n) = tr.next {
                    for k in 0..AFARS_Z_HEAD_DIM {
                        y[n][k] += mu * diff[k];
                    }
                }
            }
        }

        for m in 0..self.n_basis {
            if self.lock_head0[m] {
                y[m][0] = x[m][0];
            }
        }
    }
}
