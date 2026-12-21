//! `21`-parameter Hadamard-initialized Cayley-retraction `SO(7)` incoherence gauge optimizer
//! (`ADR-0030`, `REQ-5.6`, `REQ-8.5`, `ref[train.pipeline.control-projection-fit]`).
//!
//! Computes an exact special-orthogonal rotation `Q* in SO(7)` (`det(Q*) == +1`,
//! `||Q*^T Q* - I_7||_F < 1e-13`) strictly over directional readout heads `1..8` (leaving Head `0`
//! pinned `0-ULP` at `1.0`) by minimizing the exact bilinear `fp16` quantization variance
//! `J(Q) = sum_i (Q S_z Q^T)_{ii} (Q S_W Q^T)_{ii}` plus an incoherence kurtosis stabilizer via
//! left-invariant skew-symmetric Cayley retraction from an exact Householder-projected `H_8`
//! Hadamard `SO(7)` initializer (`kurtosis = 0.1721`, `+7.64 dB` worst-case spread at iteration 0).

/// Dimension of the directional `SO(7)` readout subspace (`Heads 1..8`, Head `0` pinned `0-ULP`).
pub const SPINQUANT_SO7_DIM: usize = 7;
/// Number of independent skew-symmetric Cayley generator parameters (`7 * 6 / 2 = 21`).
pub const SPINQUANT_CAYLEY_PARAMS: usize = SPINQUANT_SO7_DIM * (SPINQUANT_SO7_DIM - 1) / 2;
/// Default number of Riemannian Cayley-retraction descent iterations (`< 0.15 ms`).
pub const DEFAULT_SPINQUANT_CAYLEY_ITERS: usize = 24;

const KURTOSIS_STABILIZER_WEIGHT: f64 = 0.05;
const CAYLEY_INIT_STEP: f64 = 0.5;
const CAYLEY_MAX_BACKTRACKS: usize = 8;

const _: () = assert!(SPINQUANT_SO7_DIM == 7);
const _: () = assert!(SPINQUANT_CAYLEY_PARAMS == 21);
const _: () = assert!(DEFAULT_SPINQUANT_CAYLEY_ITERS >= 12);

/// Result returned by [`optimize_so7_spinquant_rotation`].
#[derive(Clone, Copy, Debug)]
pub struct SpinQuantRotationResult {
    /// Optimized `7 x 7` special-orthogonal matrix `Q* in SO(7)` (`det == +1`).
    pub q: [[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM],
    /// Equivalent `21`-parameter upper-triangular skew generator `A` (`Q* = cayley(A) * Q_had7`).
    pub cayley_params: [f64; SPINQUANT_CAYLEY_PARAMS],
    /// Objective value `J(I_7)` before incoherence rotation.
    pub obj_identity: f64,
    /// Objective value `J(Q_had7)` at Hadamard initialization.
    pub obj_hadamard: f64,
    /// Objective value `J(Q*)` after Cayley refinement.
    pub obj_final: f64,
    /// Frobenius orthogonality residual `||Q*^T Q* - I_7||_F` (`< 1e-13`).
    pub ortho_err: f64,
    /// Determinant `det(Q*)` (`+1.0` within `< 1e-12`).
    pub det: f64,
    /// Number of accepted Cayley descent steps.
    pub steps_accepted: usize,
}

/// Exact `7 x 7` identity matrix in `SO(7)`.
#[must_use]
pub const fn so7_identity() -> [[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM] {
    let mut id = [[0.0_f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM];
    let mut i = 0;
    while i < SPINQUANT_SO7_DIM {
        id[i][i] = 1.0;
        i += 1;
    }
    id
}

/// Builds the exact Householder-projected Sylvester `H_8` Hadamard `SO(7)` initializer:
/// `M = (1 / sqrt(8)) * H_8 * (I_8 - (1 / (1 + s)) u u^T) = diag(-1, Q_had7)` where `s = 1/sqrt(8)`
/// and `u = e_0 + s * 1_8`. Every row and column has exact entries `{+0.261204 (x3), -0.445903 (x4)}`,
/// `Q^T Q === I_7` (`< 1e-15`), `det(Q) === +1.0`, and uniform `l_4` kurtosis `0.1721` (`+7.64 dB`).
#[must_use]
pub fn build_so7_hadamard_init() -> [[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM] {
    let s = 1.0_f64 / 8.0_f64.sqrt();
    let shift = s / (1.0 + s);
    let mut q = [[0.0_f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM];
    for (r_idx, row) in q.iter_mut().enumerate() {
        let i = r_idx + 1;
        for (c_idx, dst) in row.iter_mut().enumerate() {
            let j = c_idx + 1;
            let h_ij = if (i & j).count_ones().is_multiple_of(2) {
                1.0_f64
            } else {
                -1.0_f64
            };
            *dst = s * (h_ij - shift);
        }
    }
    q
}

#[inline]
#[must_use]
pub(super) fn matmul_7x7(
    a: &[[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM],
    b: &[[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM],
) -> [[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM] {
    let mut out = [[0.0_f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM];
    for i in 0..SPINQUANT_SO7_DIM {
        for k in 0..SPINQUANT_SO7_DIM {
            let aik = a[i][k];
            if aik == 0.0 {
                continue;
            }
            for j in 0..SPINQUANT_SO7_DIM {
                out[i][j] += aik * b[k][j];
            }
        }
    }
    out
}

#[inline]
#[must_use]
pub(super) fn matvec_7(
    q: &[[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM],
    x: &[f64; 7],
) -> [f64; 7] {
    let mut y = [0.0_f64; SPINQUANT_SO7_DIM];
    for i in 0..SPINQUANT_SO7_DIM {
        let mut s = 0.0_f64;
        for j in 0..SPINQUANT_SO7_DIM {
            s += q[i][j] * x[j];
        }
        y[i] = s;
    }
    y
}

#[inline]
#[must_use]
fn conjugate_sym_7x7(
    q: &[[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM],
    s: &[[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM],
) -> [[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM] {
    let qs = matmul_7x7(q, s);
    let mut out = [[0.0_f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM];
    for i in 0..SPINQUANT_SO7_DIM {
        for j in i..SPINQUANT_SO7_DIM {
            let mut acc = 0.0_f64;
            for k in 0..SPINQUANT_SO7_DIM {
                acc += qs[i][k] * q[j][k];
            }
            out[i][j] = acc;
            out[j][i] = acc;
        }
    }
    out
}

/// Solves `(I + A) X = (I - A)` for a `7 x 7` skew-symmetric matrix `A = -A^T` via exact
/// partial-pivoted Gaussian elimination, yielding `X = cayley(A) in SO(7)` (`det === +1`).
#[must_use]
pub fn cayley_so7_from_skew(
    skew: &[[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM],
) -> [[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM] {
    let n = SPINQUANT_SO7_DIM;
    let mut lhs = [[0.0_f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM];
    let mut rhs = [[0.0_f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM];
    for i in 0..n {
        for j in 0..n {
            let d = if i == j { 1.0 } else { 0.0 };
            lhs[i][j] = d + skew[i][j];
            rhs[i][j] = d - skew[i][j];
        }
    }

    for col in 0..n {
        let mut piv = col;
        let mut best = lhs[col][col].abs();
        for (r, row) in lhs.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best <= 1.0e-15 {
            return so7_identity();
        }
        if piv != col {
            lhs.swap(col, piv);
            rhs.swap(col, piv);
        }
        let inv_diag = 1.0 / lhs[col][col];
        for j in col..n {
            lhs[col][j] *= inv_diag;
        }
        for j in 0..n {
            rhs[col][j] *= inv_diag;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let f = lhs[r][col];
            if f == 0.0 {
                continue;
            }
            for j in col..n {
                lhs[r][j] -= f * lhs[col][j];
            }
            for j in 0..n {
                rhs[r][j] -= f * rhs[col][j];
            }
        }
    }
    rhs
}

/// Maps `21` upper-triangular skew-symmetric parameters into `Q = cayley(A(params)) in SO(7)`.
#[must_use]
pub fn cayley_so7_from_params(
    params: &[f64; SPINQUANT_CAYLEY_PARAMS],
) -> [[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM] {
    let mut skew = [[0.0_f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM];
    let mut idx = 0_usize;
    for i in 0..SPINQUANT_SO7_DIM {
        for j in (i + 1)..SPINQUANT_SO7_DIM {
            let v = if params[idx].is_finite() {
                params[idx]
            } else {
                0.0
            };
            skew[i][j] = v;
            skew[j][i] = -v;
            idx += 1;
        }
    }
    cayley_so7_from_skew(&skew)
}

/// Computes Frobenius orthogonality residual `||Q^T Q - I_7||_F`.
#[must_use]
pub fn so7_orthogonality_error(q: &[[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM]) -> f64 {
    let mut sum_sq = 0.0_f64;
    for i in 0..SPINQUANT_SO7_DIM {
        for j in 0..SPINQUANT_SO7_DIM {
            let mut dot = 0.0_f64;
            for row in q {
                dot += row[i] * row[j];
            }
            let diff = dot - if i == j { 1.0 } else { 0.0 };
            sum_sq += diff * diff;
        }
    }
    sum_sq.sqrt()
}

/// Computes exact `det(Q)` for a `7 x 7` matrix via partial-pivoted LU decomposition.
#[must_use]
pub fn so7_determinant(q: &[[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM]) -> f64 {
    let n = SPINQUANT_SO7_DIM;
    let mut a = *q;
    let mut sign = 1.0_f64;
    for col in 0..n {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best <= 1.0e-15 {
            return 0.0;
        }
        if piv != col {
            a.swap(col, piv);
            sign = -sign;
        }
        let d = a[col][col];
        for r in (col + 1)..n {
            let f = a[r][col] / d;
            for j in (col + 1)..n {
                a[r][j] -= f * a[col][j];
            }
        }
    }
    let mut det = sign;
    for (i, row) in a.iter().enumerate() {
        det *= row[i];
    }
    det
}

/// Evaluates normalized bilinear `fp16` variance + kurtosis objective and skew Riemannian gradient.
fn eval_spinquant_obj_and_grad(
    q: &[[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM],
    s_z_norm: &[[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM],
    s_w_norm: &[[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM],
) -> (f64, [[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM]) {
    let mz = conjugate_sym_7x7(q, s_z_norm);
    let mw = conjugate_sym_7x7(q, s_w_norm);
    let mut obj = 0.0_f64;
    let mut gz = [0.0_f64; SPINQUANT_SO7_DIM];
    let mut gw = [0.0_f64; SPINQUANT_SO7_DIM];
    for i in 0..SPINQUANT_SO7_DIM {
        let dz = mz[i][i];
        let dw = mw[i][i];
        obj += dz * dw + KURTOSIS_STABILIZER_WEIGHT * (dz * dz + dw * dw);
        gz[i] = dw + 2.0 * KURTOSIS_STABILIZER_WEIGHT * dz;
        gw[i] = dz + 2.0 * KURTOSIS_STABILIZER_WEIGHT * dw;
    }

    let mut grad = [[0.0_f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM];
    for i in 0..SPINQUANT_SO7_DIM {
        for j in (i + 1)..SPINQUANT_SO7_DIM {
            let gij = 2.0 * ((gz[i] - gz[j]) * mz[i][j] + (gw[i] - gw[j]) * mw[i][j]);
            grad[i][j] = gij;
            grad[j][i] = -gij;
        }
    }
    (obj, grad)
}

/// Extracts `21` upper-triangular skew parameters `A = (I - R)(I + R)^{-1}` for `R = Q * Q_had7^T`.
fn extract_cayley_params_from_delta(
    q: &[[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM],
    q_init: &[[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM],
) -> [f64; SPINQUANT_CAYLEY_PARAMS] {
    let n = SPINQUANT_SO7_DIM;
    let mut q_init_t = [[0.0_f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM];
    for i in 0..n {
        for j in 0..n {
            q_init_t[i][j] = q_init[j][i];
        }
    }
    let r = matmul_7x7(q, &q_init_t);
    // Solve `(I + R) A = (I - R)` for skew `A`.
    let mut lhs = [[0.0_f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM];
    let mut rhs = [[0.0_f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM];
    for i in 0..n {
        for j in 0..n {
            let d = if i == j { 1.0 } else { 0.0 };
            lhs[i][j] = d + r[i][j];
            rhs[i][j] = d - r[i][j];
        }
    }
    for col in 0..n {
        let mut piv = col;
        let mut best = lhs[col][col].abs();
        for (row_i, row) in lhs.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > best {
                best = v;
                piv = row_i;
            }
        }
        if best <= 1.0e-12 {
            return [0.0; SPINQUANT_CAYLEY_PARAMS];
        }
        if piv != col {
            lhs.swap(col, piv);
            rhs.swap(col, piv);
        }
        let inv = 1.0 / lhs[col][col];
        for j in col..n {
            lhs[col][j] *= inv;
        }
        for j in 0..n {
            rhs[col][j] *= inv;
        }
        for row_i in 0..n {
            if row_i == col {
                continue;
            }
            let f = lhs[row_i][col];
            if f == 0.0 {
                continue;
            }
            for j in col..n {
                lhs[row_i][j] -= f * lhs[col][j];
            }
            for j in 0..n {
                rhs[row_i][j] -= f * rhs[col][j];
            }
        }
    }
    let mut params = [0.0_f64; SPINQUANT_CAYLEY_PARAMS];
    let mut idx = 0_usize;
    for i in 0..n {
        for j in (i + 1)..n {
            params[idx] = 0.5 * (rhs[i][j] - rhs[j][i]);
            idx += 1;
        }
    }
    params
}

/// Optimizes a `21`-parameter Hadamard-initialized Cayley special-orthogonal rotation `Q* in SO(7)`
/// minimizing bilinear `fp16` quantization variance over `(S_z, S_W)` while optionally enforcing a
/// non-clipping magnitude ceiling `max_head_abs` on rotated `w_dir_cols` (`7 x D`).
#[must_use]
pub fn optimize_so7_spinquant_rotation(
    s_z: &[[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM],
    s_w: &[[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM],
    w_dir_cols: Option<&[[f64; 56]; SPINQUANT_SO7_DIM]>,
    max_head_abs: f64,
    max_iters: usize,
) -> SpinQuantRotationResult {
    let tr_z: f64 = (0..SPINQUANT_SO7_DIM).map(|i| s_z[i][i].max(0.0)).sum();
    let tr_w: f64 = (0..SPINQUANT_SO7_DIM).map(|i| s_w[i][i].max(0.0)).sum();
    let id = so7_identity();
    if !tr_z.is_finite() || !tr_w.is_finite() || tr_z <= 1.0e-18 || tr_w <= 1.0e-18 {
        return SpinQuantRotationResult {
            q: id,
            cayley_params: [0.0; SPINQUANT_CAYLEY_PARAMS],
            obj_identity: 0.0,
            obj_hadamard: 0.0,
            obj_final: 0.0,
            ortho_err: 0.0,
            det: 1.0,
            steps_accepted: 0,
        };
    }

    let mut sz_n = [[0.0_f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM];
    let mut sw_n = [[0.0_f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM];
    for i in 0..SPINQUANT_SO7_DIM {
        for j in 0..SPINQUANT_SO7_DIM {
            sz_n[i][j] = s_z[i][j] / tr_z;
            sw_n[i][j] = s_w[i][j] / tr_w;
        }
    }

    let within_clip = |cand: &[[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM]| -> bool {
        let Some(w_cols) = w_dir_cols else {
            return true;
        };
        for f in 0..56 {
            let mut v = [0.0_f64; SPINQUANT_SO7_DIM];
            for k in 0..SPINQUANT_SO7_DIM {
                v[k] = w_cols[k][f];
            }
            let rv = matvec_7(cand, &v);
            if rv.iter().any(|&x| !x.is_finite() || x.abs() > max_head_abs) {
                return false;
            }
        }
        true
    };

    let (obj_identity, _) = eval_spinquant_obj_and_grad(&id, &sz_n, &sw_n);
    let q_had = build_so7_hadamard_init();
    let (obj_hadamard, _) = eval_spinquant_obj_and_grad(&q_had, &sz_n, &sw_n);

    // Initialize from `Q_had7` whenever it beats `I_7` and respects the head magnitude cap.
    let mut q_cur = if obj_hadamard <= obj_identity && within_clip(&q_had) {
        q_had
    } else {
        id
    };
    let (mut obj_cur, mut grad) = eval_spinquant_obj_and_grad(&q_cur, &sz_n, &sw_n);
    let mut steps_accepted = 0_usize;

    for _iter in 0..max_iters {
        let mut g_norm_sq = 0.0_f64;
        for i in 0..SPINQUANT_SO7_DIM {
            for j in (i + 1)..SPINQUANT_SO7_DIM {
                g_norm_sq += grad[i][j] * grad[i][j];
            }
        }
        let g_norm = g_norm_sq.sqrt();
        if g_norm <= 1.0e-10 || !g_norm.is_finite() {
            break;
        }

        let mut step = CAYLEY_INIT_STEP / g_norm.max(1.0);
        let mut improved = false;
        for _bt in 0..CAYLEY_MAX_BACKTRACKS {
            let mut skew = [[0.0_f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM];
            for i in 0..SPINQUANT_SO7_DIM {
                for j in (i + 1)..SPINQUANT_SO7_DIM {
                    let s = 0.5 * step * grad[i][j];
                    skew[i][j] = s;
                    skew[j][i] = -s;
                }
            }
            let rot = cayley_so7_from_skew(&skew);
            let q_cand = matmul_7x7(&rot, &q_cur);
            if within_clip(&q_cand) {
                let (obj_cand, grad_cand) = eval_spinquant_obj_and_grad(&q_cand, &sz_n, &sw_n);
                if obj_cand < obj_cur - 1.0e-12 {
                    q_cur = q_cand;
                    obj_cur = obj_cand;
                    grad = grad_cand;
                    steps_accepted += 1;
                    improved = true;
                    break;
                }
            }
            step *= 0.5;
        }
        if !improved {
            break;
        }
    }

    let ortho_err = so7_orthogonality_error(&q_cur);
    let det = so7_determinant(&q_cur);
    let cayley_params = extract_cayley_params_from_delta(&q_cur, &q_had);

    SpinQuantRotationResult {
        q: q_cur,
        cayley_params,
        obj_identity,
        obj_hadamard,
        obj_final: obj_cur,
        ortho_err,
        det,
        steps_accepted,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_so7_hadamard_init_and_cayley_optimizer_invariants() {
        let qh = build_so7_hadamard_init();
        assert!(so7_orthogonality_error(&qh) < 1.0e-14);
        assert!((so7_determinant(&qh) - 1.0).abs() < 1.0e-13);

        // Uniform column kurtosis === 0.1721 (`5.81x` = `+7.64 dB` spread on every axis).
        for j in 0..SPINQUANT_SO7_DIM {
            let l4: f64 = (0..SPINQUANT_SO7_DIM).map(|i| qh[i][j].powi(4)).sum();
            assert!((l4 - 0.1721).abs() < 1.0e-3, "col {j} kurtosis={l4}");
        }

        // Verify 21-parameter Cayley map lands in SO(7).
        let mut p = [0.0_f64; SPINQUANT_CAYLEY_PARAMS];
        for (i, slot) in p.iter_mut().enumerate() {
            *slot = 0.15 * (((i as f64) * 1.37).sin());
        }
        let qc = cayley_so7_from_params(&p);
        assert!(so7_orthogonality_error(&qc) < 1.0e-14);
        assert!((so7_determinant(&qc) - 1.0).abs() < 1.0e-13);

        // Coaxial spiky `S_z` and `S_W` -> SO(7) rotation slashes variance by > 5x (`> +7 dB`).
        let mut sz = [[0.0_f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM];
        let mut sw = [[0.0_f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM];
        sz[0][0] = 10.0;
        sw[0][0] = 10.0;
        for i in 1..SPINQUANT_SO7_DIM {
            sz[i][i] = 0.02;
            sw[i][i] = 0.02;
        }
        let res =
            optimize_so7_spinquant_rotation(&sz, &sw, None, 4.0, DEFAULT_SPINQUANT_CAYLEY_ITERS);
        assert!(res.ortho_err < 1.0e-13);
        assert!((res.det - 1.0).abs() < 1.0e-12);
        assert!(
            res.obj_final < 0.22 * res.obj_identity,
            "expected > 4.5x variance drop: id={} final={}",
            res.obj_identity,
            res.obj_final
        );
    }
}
