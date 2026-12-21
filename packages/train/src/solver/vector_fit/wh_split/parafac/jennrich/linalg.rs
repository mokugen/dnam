//! Complex linear-algebra primitives (`24 x 24` Hermitian Jacobi eigendecomposition, `<= 4 x 4`
//! complex linear solver, and `<= 4 x 4` shifted complex Hessenberg QR Schur eigensolver) for
//! closed-form Jennrich `CP/PARAFAC` (`ADR-0030`, `ref[train.pipeline.physics-probe]`).

use super::super::PARAFAC_ERB_BANDS;
use super::PARAFAC_MAX_RANK;

#[inline]
pub(in crate::solver::vector_fit::wh_split::parafac) fn cadd(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

#[inline]
pub(in crate::solver::vector_fit::wh_split::parafac) fn csub(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline]
pub(in crate::solver::vector_fit::wh_split::parafac) fn cmul(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

#[inline]
pub(in crate::solver::vector_fit::wh_split::parafac) fn cconj(a: [f64; 2]) -> [f64; 2] {
    [a[0], -a[1]]
}

#[inline]
pub(in crate::solver::vector_fit::wh_split::parafac) fn cnorm2(a: [f64; 2]) -> f64 {
    a[0] * a[0] + a[1] * a[1]
}

#[inline]
pub(in crate::solver::vector_fit::wh_split::parafac) fn cdiv(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    let d = cnorm2(b).max(1.0e-30);
    [
        (a[0] * b[0] + a[1] * b[1]) / d,
        (a[1] * b[0] - a[0] * b[1]) / d,
    ]
}

#[inline]
fn csqrt(z: [f64; 2]) -> [f64; 2] {
    let r = z[0].hypot(z[1]);
    if r <= 1.0e-30 {
        return [0.0, 0.0];
    }
    let re = (0.5 * (r + z[0])).max(0.0).sqrt();
    let im = (0.5 * (r - z[0])).max(0.0).sqrt();
    [re, if z[1] < 0.0 { -im } else { im }]
}

pub(super) fn normalize_complex_vec(v: &mut [[f64; 2]]) {
    let norm = v.iter().map(|&z| cnorm2(z)).sum::<f64>().sqrt();
    if norm > 1.0e-30 {
        let inv = 1.0 / norm;
        for z in v.iter_mut() {
            z[0] *= inv;
            z[1] *= inv;
        }
    }
}

/// Exact complex Hermitian Jacobi eigendecomposition of an `n x n` (`1 <= n <= 24`) Hermitian matrix.
/// Returns `(eigenvalues_desc, eigenvectors_cols)` where `eigenvectors_cols[r][i]` is row `i`
/// of the `r`-th unit eigenvector.
pub(in crate::solver::vector_fit::wh_split::parafac) fn hermitian_jacobi_eigen_n(
    g_in: &[[f64; 2]],
    n: usize,
) -> (Vec<f64>, Vec<Vec<[f64; 2]>>) {
    let mut g = g_in[..n * n].to_vec();
    for p in 0..n {
        g[p * n + p][1] = 0.0;
        for q in (p + 1)..n {
            let avg = [
                0.5 * (g[p * n + q][0] + g[q * n + p][0]),
                0.5 * (g[p * n + q][1] - g[q * n + p][1]),
            ];
            g[p * n + q] = avg;
            g[q * n + p] = cconj(avg);
        }
    }
    let mut v = vec![[0.0_f64; 2]; n * n];
    for i in 0..n {
        v[i * n + i] = [1.0, 0.0];
    }

    for _sweep in 0..12 {
        let mut max_diag = 0.0_f64;
        let mut max_off = 0.0_f64;
        for p in 0..n {
            max_diag = max_diag.max(g[p * n + p][0].abs());
            for q in (p + 1)..n {
                max_off = max_off.max(cnorm2(g[p * n + q]).sqrt());
            }
        }
        if max_off <= 1.0e-13 * max_diag.max(1.0e-30) {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let g_pq = g[p * n + q];
                let r = g_pq[0].hypot(g_pq[1]);
                let diag_scale = (g[p * n + p][0].abs() + g[q * n + q][0].abs()).max(1.0e-30);
                if r <= 1.0e-14 * diag_scale {
                    continue;
                }
                let u = [g_pq[0] / r, g_pq[1] / r];
                let u_conj = [u[0], -u[1]];
                let g_pp = g[p * n + p][0];
                let g_qq = g[q * n + q][0];
                let tau = (g_qq - g_pp) / (2.0 * r);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                g[p * n + p] = [g_pp - t * r, 0.0];
                g[q * n + q] = [g_qq + t * r, 0.0];
                g[p * n + q] = [0.0, 0.0];
                g[q * n + p] = [0.0, 0.0];

                for k in 0..n {
                    if k == p || k == q {
                        continue;
                    }
                    let g_kp = g[k * n + p];
                    let g_kq = g[k * n + q];
                    let su_kq = cmul(u_conj, g_kq);
                    let su_kp = cmul(u, g_kp);
                    let n_kp = [c * g_kp[0] - s * su_kq[0], c * g_kp[1] - s * su_kq[1]];
                    let n_kq = [s * su_kp[0] + c * g_kq[0], s * su_kp[1] + c * g_kq[1]];
                    g[k * n + p] = n_kp;
                    g[p * n + k] = cconj(n_kp);
                    g[k * n + q] = n_kq;
                    g[q * n + k] = cconj(n_kq);
                }
                for i in 0..n {
                    let v_ip = v[i * n + p];
                    let v_iq = v[i * n + q];
                    let su_iq = cmul(u_conj, v_iq);
                    let su_ip = cmul(u, v_ip);
                    v[i * n + p] = [c * v_ip[0] - s * su_iq[0], c * v_ip[1] - s * su_iq[1]];
                    v[i * n + q] = [s * su_ip[0] + c * v_iq[0], s * su_ip[1] + c * v_iq[1]];
                }
            }
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| g[b * n + b][0].total_cmp(&g[a * n + a][0]));
    let mut vals = vec![0.0_f64; n];
    let mut cols = Vec::with_capacity(n);
    for (dst_idx, &src_col) in order.iter().enumerate() {
        vals[dst_idx] = g[src_col * n + src_col][0];
        let mut col = vec![[0.0_f64; 2]; n];
        for (i, dst) in col.iter_mut().enumerate() {
            *dst = v[i * n + src_col];
        }
        cols.push(col);
    }
    (vals, cols)
}

/// Exact complex Hermitian Jacobi eigendecomposition of a `24 x 24` Hermitian matrix `g_in`.
pub(super) fn hermitian_jacobi_eigen_24(
    g_in: &[[f64; 2]; PARAFAC_ERB_BANDS * PARAFAC_ERB_BANDS],
) -> ([f64; PARAFAC_ERB_BANDS], Vec<[[f64; 2]; PARAFAC_ERB_BANDS]>) {
    const N: usize = PARAFAC_ERB_BANDS;
    let (v_vec, c_vec) = hermitian_jacobi_eigen_n(g_in, N);
    let mut vals = [0.0_f64; N];
    vals.copy_from_slice(&v_vec);
    let cols = c_vec
        .into_iter()
        .map(|col| {
            let mut arr = [[0.0_f64; 2]; N];
            arr.copy_from_slice(&col);
            arr
        })
        .collect();
    (vals, cols)
}

/// Solves an `n x n` (`n <= 5`) complex linear system `A x = b` via partial-pivoting Gaussian
/// elimination. Returns `None` when `A` is numerically singular.
pub(in crate::solver::vector_fit::wh_split::parafac) fn solve_complex_linear_small(
    a_in: &[[f64; 2]],
    b_in: &[[f64; 2]],
    n: usize,
) -> Option<Vec<[f64; 2]>> {
    if n == 0 || a_in.len() < n * n || b_in.len() < n {
        return None;
    }
    let mut a = a_in[..n * n].to_vec();
    let mut b = b_in[..n].to_vec();
    let mut max_a = 0.0_f64;
    for &z in &a {
        max_a = max_a.max(cnorm2(z));
    }
    let piv_floor = (max_a * 1.0e-22).max(1.0e-30);

    for k in 0..n {
        let mut piv_row = k;
        let mut piv_norm2 = cnorm2(a[k * n + k]);
        for r in (k + 1)..n {
            let n2 = cnorm2(a[r * n + k]);
            if n2 > piv_norm2 {
                piv_norm2 = n2;
                piv_row = r;
            }
        }
        if piv_norm2 <= piv_floor {
            return None;
        }
        if piv_row != k {
            for c in k..n {
                a.swap(k * n + c, piv_row * n + c);
            }
            b.swap(k, piv_row);
        }
        let diag = a[k * n + k];
        for r in (k + 1)..n {
            let fac = cdiv(a[r * n + k], diag);
            a[r * n + k] = [0.0, 0.0];
            for c in (k + 1)..n {
                a[r * n + c] = csub(a[r * n + c], cmul(fac, a[k * n + c]));
            }
            b[r] = csub(b[r], cmul(fac, b[k]));
        }
    }

    let mut x = vec![[0.0_f64; 2]; n];
    for r in (0..n).rev() {
        let mut rhs = b[r];
        for c in (r + 1)..n {
            rhs = csub(rhs, cmul(a[r * n + c], x[c]));
        }
        x[r] = cdiv(rhs, a[r * n + r]);
    }
    Some(x)
}

/// Computes `A * B^{-1}` for `n x n` (`n <= 4`) complex matrices.
pub(in crate::solver::vector_fit::wh_split::parafac) fn mul_right_inv_small(
    a: &[[f64; 2]],
    b: &[[f64; 2]],
    n: usize,
) -> Option<Vec<[f64; 2]>> {
    let mut bt = vec![[0.0_f64; 2]; n * n];
    for r in 0..n {
        for c in 0..n {
            bt[c * n + r] = b[r * n + c];
        }
    }
    let mut out = vec![[0.0_f64; 2]; n * n];
    for r in 0..n {
        let row_a: Vec<[f64; 2]> = (0..n).map(|c| a[r * n + c]).collect();
        let sol = solve_complex_linear_small(&bt, &row_a, n)?;
        for c in 0..n {
            out[r * n + c] = sol[c];
        }
    }
    Some(out)
}

/// Eigenvalues and column eigenvectors returned by [`complex_eigen_small`].
pub(in crate::solver::vector_fit::wh_split::parafac) type ComplexEigenPair =
    (Vec<[f64; 2]>, Vec<Vec<[f64; 2]>>);

/// Exact complex eigenvalues and right eigenvectors of an `n x n` (`1 <= n <= 4`) complex matrix
/// via closed-form `2x2` or shifted complex Hessenberg QR Schur decomposition + back-substitution.
pub(in crate::solver::vector_fit::wh_split::parafac) fn complex_eigen_small(
    mat: &[[f64; 2]],
    n: usize,
) -> Option<ComplexEigenPair> {
    if n == 0 || n > PARAFAC_MAX_RANK || mat.len() < n * n {
        return None;
    }
    if n == 1 {
        return Some((vec![mat[0]], vec![vec![[1.0, 0.0]]]));
    }
    if n == 2 {
        let (a, b, c, d) = (mat[0], mat[1], mat[2], mat[3]);
        let tr = [0.5 * (a[0] + d[0]), 0.5 * (a[1] + d[1])];
        let hd = [0.5 * (a[0] - d[0]), 0.5 * (a[1] - d[1])];
        let sq = csqrt(cadd(cmul(hd, hd), cmul(b, c)));
        let lams = vec![cadd(tr, sq), csub(tr, sq)];
        let mut vecs = Vec::with_capacity(2);
        for &lam in &lams {
            let v0 = [[-b[0], -b[1]], csub(a, lam)];
            let v1 = [csub(d, lam), [-c[0], -c[1]]];
            let n0 = cnorm2(v0[0]) + cnorm2(v0[1]);
            let n1 = cnorm2(v1[0]) + cnorm2(v1[1]);
            let mut v = if n0 >= n1 && n0 > 1.0e-30 {
                v0.to_vec()
            } else if n1 > 1.0e-30 {
                v1.to_vec()
            } else if vecs.is_empty() {
                vec![[1.0, 0.0], [0.0, 0.0]]
            } else {
                vec![[0.0, 0.0], [1.0, 0.0]]
            };
            normalize_complex_vec(&mut v);
            vecs.push(v);
        }
        return Some((lams, vecs));
    }

    let mut h = mat[..n * n].to_vec();
    let mut q = vec![[0.0_f64; 2]; n * n];
    for i in 0..n {
        q[i * n + i] = [1.0, 0.0];
    }

    for col in 0..(n - 2) {
        for row in ((col + 2)..n).rev() {
            let a = h[(row - 1) * n + col];
            let b = h[row * n + col];
            if cnorm2(b) <= 1.0e-30 {
                continue;
            }
            let (c, s) = complex_givens_elim(a, b);
            apply_givens_left(&mut h, n, row - 1, row, col, c, s);
            apply_givens_right(&mut h, n, row - 1, row, n, c, s);
            apply_givens_right(&mut q, n, row - 1, row, n, c, s);
            h[row * n + col] = [0.0, 0.0];
        }
    }

    let mut hi = n;
    let mut iter = 0_usize;
    let mut cs = vec![(1.0_f64, [0.0_f64; 2]); n];
    while hi > 1 {
        let mut lo = hi - 1;
        while lo > 0 {
            let scale = cnorm2(h[(lo - 1) * n + (lo - 1)]).sqrt() + cnorm2(h[lo * n + lo]).sqrt();
            if cnorm2(h[lo * n + (lo - 1)]).sqrt() <= 1.0e-13 * scale.max(1.0e-15) {
                h[lo * n + (lo - 1)] = [0.0, 0.0];
                break;
            }
            lo -= 1;
        }
        if lo == hi - 1 {
            hi -= 1;
            iter = 0;
            continue;
        }
        iter += 1;
        if iter > 120 {
            break;
        }
        let m2 = hi - 2;
        let m1 = hi - 1;
        let shift = if iter.is_multiple_of(17) {
            let s = cnorm2(h[m1 * n + m2]).sqrt() + 0.37;
            [0.75 * s, 0.43 * s]
        } else {
            let (a, b, c, d) = (
                h[m2 * n + m2],
                h[m2 * n + m1],
                h[m1 * n + m2],
                h[m1 * n + m1],
            );
            let tr = [0.5 * (a[0] + d[0]), 0.5 * (a[1] + d[1])];
            let hd = [0.5 * (a[0] - d[0]), 0.5 * (a[1] - d[1])];
            let sq = csqrt(cadd(cmul(hd, hd), cmul(b, c)));
            let l1 = cadd(tr, sq);
            let l2 = csub(tr, sq);
            if cnorm2(csub(l1, d)) <= cnorm2(csub(l2, d)) {
                l1
            } else {
                l2
            }
        };

        for i in lo..hi {
            h[i * n + i] = csub(h[i * n + i], shift);
        }
        for k in lo..(hi - 1) {
            let (c, s) = complex_givens_elim(h[k * n + k], h[(k + 1) * n + k]);
            cs[k] = (c, s);
            apply_givens_left(&mut h, n, k, k + 1, k, c, s);
            h[(k + 1) * n + k] = [0.0, 0.0];
        }
        for k in lo..(hi - 1) {
            let (c, s) = cs[k];
            apply_givens_right(&mut h, n, k, k + 1, hi, c, s);
            apply_givens_right(&mut q, n, k, k + 1, n, c, s);
        }
        for i in lo..hi {
            h[i * n + i] = cadd(h[i * n + i], shift);
        }
    }

    let lams: Vec<[f64; 2]> = (0..n).map(|i| h[i * n + i]).collect();
    let mut vecs = Vec::with_capacity(n);
    for r in 0..n {
        let lam = lams[r];
        let mut y = vec![[0.0_f64; 2]; n];
        y[r] = [1.0, 0.0];
        for i in (0..r).rev() {
            let mut sum = [0.0_f64; 2];
            for j in (i + 1)..=r {
                sum = cadd(sum, cmul(h[i * n + j], y[j]));
            }
            let denom = csub(h[i * n + i], lam);
            y[i] = if cnorm2(denom) > 1.0e-24 {
                cdiv([-sum[0], -sum[1]], denom)
            } else {
                [0.0, 0.0]
            };
        }
        let mut v = vec![[0.0_f64; 2]; n];
        for i in 0..n {
            let mut acc = [0.0_f64; 2];
            for j in 0..=r {
                acc = cadd(acc, cmul(q[i * n + j], y[j]));
            }
            v[i] = acc;
        }
        normalize_complex_vec(&mut v);
        vecs.push(v);
    }
    Some((lams, vecs))
}

#[inline]
fn complex_givens_elim(a: [f64; 2], b: [f64; 2]) -> (f64, [f64; 2]) {
    let na = a[0].hypot(a[1]);
    let nb = b[0].hypot(b[1]);
    if nb <= 1.0e-30 {
        return (1.0, [0.0, 0.0]);
    }
    if na <= 1.0e-30 {
        return (0.0, [b[0] / nb, -b[1] / nb]);
    }
    let r = na.hypot(nb);
    let c = na / r;
    let phase_a = [a[0] / na, a[1] / na];
    let s = cmul(phase_a, [b[0] / r, -b[1] / r]);
    (c, s)
}

#[inline]
fn apply_givens_left(
    m: &mut [[f64; 2]],
    n: usize,
    r0: usize,
    r1: usize,
    col_start: usize,
    c: f64,
    s: [f64; 2],
) {
    let sc = cconj(s);
    for col in col_start..n {
        let x = m[r0 * n + col];
        let y = m[r1 * n + col];
        m[r0 * n + col] = cadd([c * x[0], c * x[1]], cmul(s, y));
        m[r1 * n + col] = csub([c * y[0], c * y[1]], cmul(sc, x));
    }
}

#[inline]
fn apply_givens_right(
    m: &mut [[f64; 2]],
    n: usize,
    c0: usize,
    c1: usize,
    row_end: usize,
    c: f64,
    s: [f64; 2],
) {
    let sc = cconj(s);
    for row in 0..row_end {
        let x = m[row * n + c0];
        let y = m[row * n + c1];
        m[row * n + c0] = cadd([c * x[0], c * x[1]], cmul(sc, y));
        m[row * n + c1] = csub([c * y[0], c * y[1]], cmul(s, x));
    }
}
