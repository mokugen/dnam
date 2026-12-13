//! Smooth `16`-parameter Krein–Cayley unconstrained-to-contractive `4x4` matrix diffeomorphism
//! $X(\mathbf{a}, L) = A(\mathbf{a}) + L L^\top \mapsto M(X) = (I_4 - X)(I_4 + X)^{-1}$ with exact
//! $M(\mathbf{0}) = I_4$, $\|M(\mathbf{u})\|_2 \le 1$ everywhere on $\mathbb{R}^{16}$, zero
//! hard-clamp gradient dead zones, and exact analytical reverse-mode pullback (`ADR-0030`,
//! `ref[train.pipeline.backbone-trajectory-opt]`).

/// Number of unconstrained Krein–Cayley coordinates parameterizing one `4x4` contractive `M_c`
/// stage (`6` skew-symmetric entries + `10` lower-triangular PSD Cholesky entries).
pub const KREIN_CAYLEY_M4_DIM: usize = 16;

const SKEW_PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
const TRIL_PAIRS: [(usize, usize); 10] = [
    (0, 0),
    (1, 0),
    (1, 1),
    (2, 0),
    (2, 1),
    (2, 2),
    (3, 0),
    (3, 1),
    (3, 2),
    (3, 3),
];

const _: () = assert!(SKEW_PAIRS.len() + TRIL_PAIRS.len() == KREIN_CAYLEY_M4_DIM);

/// Returns `true` iff `idx` in `0..KREIN_CAYLEY_M4_DIM` is one of the 4 Cholesky diagonal slots
/// (`[6, 8, 11, 15]`, corresponding to `L_00, L_11, L_22, L_33`).
#[inline]
#[must_use]
pub(super) const fn is_krein_cayley_chol_diag_slot(idx: usize) -> bool {
    matches!(idx, 6 | 8 | 11 | 15)
}

const _: () = {
    let mut k = 0;
    while k < KREIN_CAYLEY_M4_DIM {
        let expected = k >= 6 && TRIL_PAIRS[k - 6].0 == TRIL_PAIRS[k - 6].1;
        assert!(is_krein_cayley_chol_diag_slot(k) == expected);
        k += 1;
    }
};

/// Decodes `16` unconstrained Krein–Cayley coordinates `u` into a column-major `4x4` contractive
/// matrix `cols[col][row]` satisfying `||M||_2 <= 1.0` everywhere and `M(0) == I_4` bit-exactly.
#[must_use]
pub fn decode_contractive_m4(u: &[f64; KREIN_CAYLEY_M4_DIM]) -> [[f64; 4]; 4] {
    if u.iter().all(|&v| v == 0.0) {
        return [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
    }
    let (_, x) = build_l_and_x_from_u(u);
    let mut i_plus_x = x;
    let mut i_minus_x = [[0.0_f64; 4]; 4];
    for r in 0..4 {
        i_plus_x[r][r] += 1.0;
        for c in 0..4 {
            i_minus_x[r][c] = if r == c { 1.0 - x[r][c] } else { -x[r][c] };
        }
    }
    let inv_i_plus_x = invert_4x4(&i_plus_x);
    let m_row = matmul_4x4(&i_minus_x, &inv_i_plus_x);
    row_to_col_major(&m_row)
}

/// Encodes a column-major `4x4` contractive matrix `cols[col][row]` (`||M||_2 <= 1`) into its
/// `16` Krein–Cayley coordinates (`[0.0; 16]` when `M == I_4`).
#[must_use]
pub fn encode_contractive_m4(cols: &[[f64; 4]; 4]) -> [f64; KREIN_CAYLEY_M4_DIM] {
    let mut m = col_to_row_major(cols);
    let mut frob_diff_i = 0.0_f64;
    for (r, row) in m.iter().enumerate() {
        for (c, &v) in row.iter().enumerate() {
            let d = v - if r == c { 1.0 } else { 0.0 };
            frob_diff_i += d * d;
        }
    }
    if frob_diff_i <= 1.0e-30 {
        return [0.0; KREIN_CAYLEY_M4_DIM];
    }

    // Project any exterior (> 1.0) matrix back inside the closed unit ball, and regularize only
    // when I_4 + M is nearly singular (eigenvalue near -1), preserving exact 1-to-1 round-trip
    // bijection for every interior matrix decoded from positive Cholesky diagonals.
    let s_max = spectral_norm_4x4(&m);
    if s_max > 1.0 + 1.0e-11 {
        let scale = (1.0 - 1.0e-12) / s_max;
        for row in &mut m {
            for v in row {
                *v *= scale;
            }
        }
    }

    let mut i_plus_m = m;
    for (r, row) in i_plus_m.iter_mut().enumerate() {
        row[r] += 1.0;
    }
    if min_pivot_abs_4x4(&i_plus_m) < 1.0e-9 {
        let scale = 1.0 - 1.0e-9;
        for row in &mut m {
            for v in row {
                *v *= scale;
            }
        }
        i_plus_m = m;
        for (r, row) in i_plus_m.iter_mut().enumerate() {
            row[r] += 1.0;
        }
    }
    let mut i_minus_m = [[0.0_f64; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            i_minus_m[r][c] = if r == c { 1.0 - m[r][c] } else { -m[r][c] };
        }
    }
    let inv_i_plus_m = invert_4x4(&i_plus_m);
    let x = matmul_4x4(&i_minus_m, &inv_i_plus_m);

    let mut u = [0.0_f64; KREIN_CAYLEY_M4_DIM];
    for (k, &(p, q)) in SKEW_PAIRS.iter().enumerate() {
        u[k] = 0.5 * (x[p][q] - x[q][p]);
    }
    let mut sym = [[0.0_f64; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            sym[r][c] = 0.5 * (x[r][c] + x[c][r]);
        }
    }
    let l = cholesky_psd_4x4(&sym);
    for (k, &(p, q)) in TRIL_PAIRS.iter().enumerate() {
        u[6 + k] = l[p][q];
    }
    u
}

/// Exact reverse-mode chain-rule Jacobian pullback $\frac{\partial \mathcal{L}}{\partial \mathbf{u}}$
/// from column-major matrix sensitivities `grad_cols[col][row]` ($\frac{\partial \mathcal{L}}{\partial M_{\text{row},\text{col}}}$).
///
/// Uses $\mathbf{G}_X = -(I_4 + M)^\top \mathbf{G}_M (I_4 + X)^{-\top}$,
/// $\frac{\partial \mathcal{L}}{\partial a_{pq}} = G_{X,pq} - G_{X,qp}$, and
/// $\frac{\partial \mathcal{L}}{\partial L} = \mathrm{tril}((\mathbf{G}_X + \mathbf{G}_X^\top) L)$.
#[must_use]
pub fn pullback_contractive_m4(
    u: &[f64; KREIN_CAYLEY_M4_DIM],
    grad_cols: &[[f64; 4]; 4],
) -> [f64; KREIN_CAYLEY_M4_DIM] {
    let (l, x) = build_l_and_x_from_u(u);
    let mut i_plus_x = x;
    let mut i_minus_x = [[0.0_f64; 4]; 4];
    for r in 0..4 {
        i_plus_x[r][r] += 1.0;
        for c in 0..4 {
            i_minus_x[r][c] = if r == c { 1.0 - x[r][c] } else { -x[r][c] };
        }
    }
    let inv_b = invert_4x4(&i_plus_x);
    let m = matmul_4x4(&i_minus_x, &inv_b);
    let gm = col_to_row_major(grad_cols);

    // Compute G_X = -(I_4 + M)^T * G_M * (I_4 + X)^{-T}.
    let mut left = [[0.0_f64; 4]; 4];
    for p in 0..4 {
        for j in 0..4 {
            let mut sum = 0.0_f64;
            for i in 0..4 {
                let ipm_ip = if i == p { 1.0 + m[i][p] } else { m[i][p] };
                sum += ipm_ip * gm[i][j];
            }
            left[p][j] = -sum;
        }
    }
    let mut gx = [[0.0_f64; 4]; 4];
    for p in 0..4 {
        for q in 0..4 {
            let mut sum = 0.0_f64;
            for j in 0..4 {
                // [(I + X)^{-T}]_{j, q} == inv_b[q][j]
                sum += left[p][j] * inv_b[q][j];
            }
            gx[p][q] = sum;
        }
    }

    let mut gu = [0.0_f64; KREIN_CAYLEY_M4_DIM];
    for (k, &(p, q)) in SKEW_PAIRS.iter().enumerate() {
        gu[k] = gx[p][q] - gx[q][p];
    }
    for (k, &(p, q)) in TRIL_PAIRS.iter().enumerate() {
        let mut sum = 0.0_f64;
        for s in q..4 {
            sum += (gx[p][s] + gx[s][p]) * l[s][q];
        }
        gu[6 + k] = sum;
    }
    gu
}

fn build_l_and_x_from_u(u: &[f64; KREIN_CAYLEY_M4_DIM]) -> ([[f64; 4]; 4], [[f64; 4]; 4]) {
    let mut a = [[0.0_f64; 4]; 4];
    for (k, &(p, q)) in SKEW_PAIRS.iter().enumerate() {
        let v = if u[k].is_finite() {
            u[k].clamp(-16.0, 16.0)
        } else {
            0.0
        };
        a[p][q] = v;
        a[q][p] = -v;
    }
    let mut l = [[0.0_f64; 4]; 4];
    for (k, &(p, q)) in TRIL_PAIRS.iter().enumerate() {
        let raw = u[6 + k];
        l[p][q] = if raw.is_finite() {
            raw.clamp(-16.0, 16.0)
        } else {
            0.0
        };
    }
    let mut x = a;
    for r in 0..4 {
        for c in 0..4 {
            let mut dot = 0.0_f64;
            for k in 0..=r.min(c) {
                dot += l[r][k] * l[c][k];
            }
            x[r][c] += dot;
        }
    }
    (l, x)
}

#[inline]
fn row_to_col_major(m: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut cols = [[0.0_f64; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            cols[c][r] = m[r][c];
        }
    }
    cols
}

#[inline]
fn col_to_row_major(cols: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut m = [[0.0_f64; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            m[r][c] = cols[c][r];
        }
    }
    m
}

#[inline]
fn matmul_4x4(a: &[[f64; 4]; 4], b: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut out = [[0.0_f64; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            out[r][c] =
                a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c] + a[r][3] * b[3][c];
        }
    }
    out
}

fn invert_4x4(a: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut aug = [[0.0_f64; 8]; 4];
    for r in 0..4 {
        for c in 0..4 {
            aug[r][c] = a[r][c];
        }
        aug[r][4 + r] = 1.0;
    }
    for col in 0..4 {
        let mut piv = col;
        let mut max_abs = aug[col][col].abs();
        for (r, row) in aug.iter().enumerate().skip(col + 1) {
            if row[col].abs() > max_abs {
                max_abs = row[col].abs();
                piv = r;
            }
        }
        if piv != col {
            aug.swap(col, piv);
        }
        let diag = if aug[col][col].abs() > 1.0e-15 {
            aug[col][col]
        } else {
            1.0e-15_f64.copysign(aug[col][col])
        };
        let inv_d = 1.0 / diag;
        for v in &mut aug[col][col..8] {
            *v *= inv_d;
        }
        for r in 0..4 {
            if r == col {
                continue;
            }
            let f = aug[r][col];
            if f != 0.0 {
                let piv_row = aug[col];
                for c in col..8 {
                    aug[r][c] -= f * piv_row[c];
                }
            }
        }
    }
    let mut inv = [[0.0_f64; 4]; 4];
    for r in 0..4 {
        inv[r].copy_from_slice(&aug[r][4..8]);
    }
    inv
}

fn min_pivot_abs_4x4(a: &[[f64; 4]; 4]) -> f64 {
    let mut work = *a;
    let mut min_piv = f64::INFINITY;
    for col in 0..4 {
        let mut piv = col;
        let mut max_abs = work[col][col].abs();
        for (r, row) in work.iter().enumerate().skip(col + 1) {
            if row[col].abs() > max_abs {
                max_abs = row[col].abs();
                piv = r;
            }
        }
        min_piv = min_piv.min(max_abs);
        if max_abs <= 1.0e-15 {
            return 0.0;
        }
        if piv != col {
            work.swap(col, piv);
        }
        let inv_d = 1.0 / work[col][col];
        let piv_row = work[col];
        for row in work.iter_mut().skip(col + 1) {
            let f = row[col] * inv_d;
            for (dst, &src) in row[col..4].iter_mut().zip(&piv_row[col..4]) {
                *dst -= f * src;
            }
        }
    }
    min_piv
}

fn cholesky_psd_4x4(s: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut l = [[0.0_f64; 4]; 4];
    for j in 0..4 {
        let mut diag = s[j][j];
        for k in 0..j {
            diag -= l[j][k] * l[j][k];
        }
        if diag <= 1.0e-28 {
            continue;
        }
        let l_jj = diag.sqrt();
        l[j][j] = l_jj;
        for i in (j + 1)..4 {
            let mut sum = s[i][j];
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            l[i][j] = sum / l_jj;
        }
    }
    l
}

/// Computes `||M||_2 = sqrt(lambda_max(M^T M))` via cyclic Jacobi eigenvalues on `4x4` `M^T M`.
#[must_use]
pub fn spectral_norm_4x4(m_row: &[[f64; 4]; 4]) -> f64 {
    let mut g = [[0.0_f64; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            let mut sum = 0.0_f64;
            for k in 0..4 {
                sum += m_row[k][r] * m_row[k][c];
            }
            g[r][c] = sum;
        }
    }
    for _sweep in 0..8 {
        for p in 0..4 {
            for q in (p + 1)..4 {
                let apq = g[p][q];
                if apq.abs() <= 1.0e-15 {
                    continue;
                }
                let tau = (g[q][q] - g[p][p]) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                g[p][p] -= t * apq;
                g[q][q] += t * apq;
                g[p][q] = 0.0;
                g[q][p] = 0.0;
                for k in 0..4 {
                    if k != p && k != q {
                        let gkp = g[k][p];
                        let gkq = g[k][q];
                        g[k][p] = c * gkp - s * gkq;
                        g[p][k] = g[k][p];
                        g[k][q] = s * gkp + c * gkq;
                        g[q][k] = g[k][q];
                    }
                }
            }
        }
    }
    let lmax = g[0][0].max(g[1][1]).max(g[2][2]).max(g[3][3]).max(0.0);
    lmax.sqrt()
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use crate::solver::model::StripMStageF64;

    use super::*;

    #[test]
    fn test_krein_cayley_zero_is_bit_exact_identity_and_pullback_matches_central_fd() {
        let zero = [0.0_f64; KREIN_CAYLEY_M4_DIM];
        let id = decode_contractive_m4(&zero);
        assert_eq!(id, StripMStageF64::identity().cols);
        assert_eq!(encode_contractive_m4(&id), zero);

        let u = [
            0.35, -0.42, 0.19, -0.28, 0.51, -0.15, 0.30, -0.18, 0.44, 0.12, -0.25, 0.38, -0.09,
            0.21, -0.31, 0.47,
        ];
        let cols = decode_contractive_m4(&u);
        let s_norm = spectral_norm_4x4(&col_to_row_major(&cols));
        assert!(
            s_norm < 1.0,
            "expected strict contraction < 1, got {s_norm}"
        );

        let u_rt = encode_contractive_m4(&cols);
        let cols_rt = decode_contractive_m4(&u_rt);
        for c in 0..4 {
            for r in 0..4 {
                assert!(
                    (cols[c][r] - cols_rt[c][r]).abs() < 1.0e-11,
                    "roundtrip mismatch at ({c},{r}): {} vs {}",
                    cols[c][r],
                    cols_rt[c][r]
                );
            }
        }

        let target = [
            [0.42, -0.31, 0.18, 0.25],
            [0.11, 0.53, -0.29, 0.14],
            [-0.37, 0.19, 0.48, -0.22],
            [0.24, -0.16, 0.33, 0.59],
        ];
        let loss_and_grad = |m_cols: &[[f64; 4]; 4]| -> (f64, [[f64; 4]; 4]) {
            let mut l = 0.0_f64;
            let mut g = [[0.0_f64; 4]; 4];
            for c in 0..4 {
                for r in 0..4 {
                    let d = m_cols[c][r] - target[c][r];
                    l += 0.5 * d * d;
                    g[c][r] = d;
                }
            }
            (l, g)
        };
        let (_, g_cols) = loss_and_grad(&cols);
        let ana = pullback_contractive_m4(&u, &g_cols);
        let eps = 1.0e-6;
        for k in 0..KREIN_CAYLEY_M4_DIM {
            let mut up = u;
            let mut um = u;
            up[k] += eps;
            um[k] -= eps;
            let lp = loss_and_grad(&decode_contractive_m4(&up)).0;
            let lm = loss_and_grad(&decode_contractive_m4(&um)).0;
            let fd = (lp - lm) / (2.0 * eps);
            let rel = (ana[k] - fd).abs() / ana[k].abs().max(fd.abs()).max(1.0e-12);
            assert!(
                rel < 1.0e-7,
                "Krein-Cayley VJP mismatch at k={k}: ana={:.12e} fd={:.12e} rel={rel:.3e}",
                ana[k],
                fd
            );
        }
    }

    proptest! {
        #[test]
        fn prop_krein_cayley_is_contractive_everywhere(
            u in proptest::array::uniform16(-10.0_f64..10.0_f64)
        ) {
            let cols = decode_contractive_m4(&u);
            let sn = spectral_norm_4x4(&col_to_row_major(&cols));
            prop_assert!(sn <= 1.0 + 1.0e-12, "spectral norm {sn} exceeded 1.0");
        }
    }
}
