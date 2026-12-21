//! Householder upper-Hessenberg reduction and implicit Francis double-shift real QR eigenvalue
//! extraction for small (`n <= 64`) real pole-relocation matrices (`ADR-0030`,
//! `ref[dsp.op-m.kautz.pole-extraction]`).

/// Computes all eigenvalues `[re, im]` of a small real `n x n` matrix (`n <= 64`) via Householder
/// upper-Hessenberg reduction followed by implicit Francis double-shift QR iterations.
#[must_use]
pub fn real_matrix_eigenvalues(mat: &[f64], n: usize) -> Vec<[f64; 2]> {
    if n == 0 || mat.len() < n * n {
        return Vec::new();
    }
    if n == 1 {
        return vec![[mat[0], 0.0]];
    }
    let mut h = mat[..n * n].to_vec();
    reduce_to_upper_hessenberg(&mut h, n);
    francis_qr_eigenvalues(&mut h, n)
}

fn reduce_to_upper_hessenberg(h: &mut [f64], n: usize) {
    if n <= 2 {
        return;
    }
    let mut v = vec![0.0_f64; n];
    for k in 0..(n - 2) {
        let mut scale = 0.0_f64;
        for i in (k + 1)..n {
            scale = scale.max(h[i * n + k].abs());
        }
        if scale <= 1.0e-30 {
            continue;
        }
        let mut sigma = 0.0_f64;
        for i in (k + 1)..n {
            let x = h[i * n + k] / scale;
            v[i] = x;
            sigma += x * x;
        }
        let norm = sigma.sqrt();
        let x0 = v[k + 1];
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        v[k + 1] = x0 - alpha;
        let beta = 2.0 / (v[k + 1] * v[k + 1] + (sigma - x0 * x0)).max(1.0e-30);

        // Left multiply: H[k+1..n, k..n] -= beta * v * (v^T H)
        for j in k..n {
            let mut dot = 0.0_f64;
            for i in (k + 1)..n {
                dot += v[i] * h[i * n + j];
            }
            let t = beta * dot;
            for i in (k + 1)..n {
                h[i * n + j] -= t * v[i];
            }
        }
        // Right multiply: H[0..n, k+1..n] -= beta * (H v) * v^T
        for i in 0..n {
            let mut dot = 0.0_f64;
            for j in (k + 1)..n {
                dot += h[i * n + j] * v[j];
            }
            let t = beta * dot;
            for j in (k + 1)..n {
                h[i * n + j] -= t * v[j];
            }
        }
        for i in (k + 2)..n {
            h[i * n + k] = 0.0;
        }
    }
}

fn francis_qr_eigenvalues(h: &mut [f64], n: usize) -> Vec<[f64; 2]> {
    let mut eigs = Vec::with_capacity(n);
    let eps = 1.0e-13_f64;
    let mut hi = n;
    let mut iter = 0_usize;
    let max_iters = 60 * n.max(1);

    while hi > 0 {
        if hi == 1 {
            eigs.push([h[0], 0.0]);
            break;
        }
        let mut lo = hi - 1;
        while lo > 0 {
            let s = h[(lo - 1) * n + (lo - 1)].abs() + h[lo * n + lo].abs();
            let thresh = eps * s.max(1.0e-15);
            if h[lo * n + (lo - 1)].abs() <= thresh {
                h[lo * n + (lo - 1)] = 0.0;
                break;
            }
            lo -= 1;
        }

        if lo == hi - 1 {
            eigs.push([h[(hi - 1) * n + (hi - 1)], 0.0]);
            hi -= 1;
            iter = 0;
            continue;
        }
        if lo == hi - 2 {
            let a = h[lo * n + lo];
            let b = h[lo * n + (lo + 1)];
            let c = h[(lo + 1) * n + lo];
            let d = h[(lo + 1) * n + (lo + 1)];
            let tr = 0.5 * (a + d);
            let half_diff = 0.5 * (a - d);
            let disc = half_diff * half_diff + b * c;
            if disc >= 0.0 {
                let s = disc.sqrt();
                eigs.push([tr + s, 0.0]);
                eigs.push([tr - s, 0.0]);
            } else {
                let s = (-disc).sqrt();
                eigs.push([tr, s]);
                eigs.push([tr, -s]);
            }
            hi -= 2;
            iter = 0;
            continue;
        }

        iter += 1;
        if iter > max_iters {
            for k in 0..hi {
                eigs.push([h[k * n + k], 0.0]);
            }
            break;
        }

        let m1 = hi - 1;
        let m2 = hi - 2;
        let (s_tr, t_det) = if iter.is_multiple_of(15) {
            let w = h[m1 * n + m2].abs() + h[m2 * n + (m2 - 1)].abs();
            (1.5 * w, w * w)
        } else {
            let a = h[m2 * n + m2];
            let b = h[m2 * n + m1];
            let c = h[m1 * n + m2];
            let d = h[m1 * n + m1];
            (a + d, a * d - b * c)
        };

        let h00 = h[lo * n + lo];
        let h01 = h[lo * n + (lo + 1)];
        let h10 = h[(lo + 1) * n + lo];
        let h11 = h[(lo + 1) * n + (lo + 1)];
        let h21 = h[(lo + 2) * n + (lo + 1)];
        let mut x = h00 * h00 + h01 * h10 - s_tr * h00 + t_det;
        let mut y = h10 * (h00 + h11 - s_tr);
        let mut z = h10 * h21;

        for k in lo..(hi - 1) {
            let is_2x2 = k == hi - 2;
            let nr = if is_2x2 { 2 } else { 3 };
            let scale = x.abs() + y.abs() + if is_2x2 { 0.0 } else { z.abs() };
            if scale <= 1.0e-30 {
                break;
            }
            let vx = x / scale;
            let vy = y / scale;
            let vz = if is_2x2 { 0.0 } else { z / scale };
            let norm = (vx * vx + vy * vy + vz * vz).sqrt();
            let alpha = if vx >= 0.0 { -norm } else { norm };
            let u0 = vx - alpha;
            let u1 = vy;
            let u2 = vz;
            let denom = u0 * u0 + u1 * u1 + u2 * u2;
            if denom <= 1.0e-30 {
                continue;
            }
            let beta = 2.0 / denom;

            let col_start = k.saturating_sub(1).max(lo);
            for j in col_start..hi {
                let mut dot = u0 * h[k * n + j] + u1 * h[(k + 1) * n + j];
                if nr == 3 {
                    dot += u2 * h[(k + 2) * n + j];
                }
                let f = beta * dot;
                h[k * n + j] -= f * u0;
                h[(k + 1) * n + j] -= f * u1;
                if nr == 3 {
                    h[(k + 2) * n + j] -= f * u2;
                }
            }
            let row_end = (k + nr + 1).min(hi);
            for i in lo..row_end {
                let mut dot = h[i * n + k] * u0 + h[i * n + (k + 1)] * u1;
                if nr == 3 {
                    dot += h[i * n + (k + 2)] * u2;
                }
                let f = beta * dot;
                h[i * n + k] -= f * u0;
                h[i * n + (k + 1)] -= f * u1;
                if nr == 3 {
                    h[i * n + (k + 2)] -= f * u2;
                }
            }

            if k + 2 < hi {
                x = h[(k + 1) * n + k];
                y = h[(k + 2) * n + k];
                z = if k + 3 < hi { h[(k + 3) * n + k] } else { 0.0 };
            }
        }
    }

    eigs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_francis_qr_eigenvalues_handles_edge_sizes_and_complex_blocks() {
        assert!(real_matrix_eigenvalues(&[], 0).is_empty());
        assert!(real_matrix_eigenvalues(&[1.0], 2).is_empty());
        assert_eq!(real_matrix_eigenvalues(&[-3.25], 1), vec![[-3.25, 0.0]]);

        let mat2 = [1.0, 2.0, 2.0, 1.0];
        let mut e2 = real_matrix_eigenvalues(&mat2, 2);
        e2.sort_by(|a, b| a[0].total_cmp(&b[0]));
        assert!((e2[0][0] + 1.0).abs() < 1.0e-12 && e2[0][1].abs() < 1.0e-12);
        assert!((e2[1][0] - 3.0).abs() < 1.0e-12 && e2[1][1].abs() < 1.0e-12);

        let mat = [
            -0.2, 1.5, 0.3, -0.1, //
            -1.5, -0.2, 0.2, 0.4, //
            0.0, 0.0, -0.5, 3.0, //
            0.0, 0.0, -3.0, -0.5,
        ];
        let mut eigs = real_matrix_eigenvalues(&mat, 4);
        eigs.sort_by(|a, b| a[1].total_cmp(&b[1]));
        assert!((eigs[0][0] + 0.5).abs() < 1.0e-10 && (eigs[0][1] + 3.0).abs() < 1.0e-10);
        assert!((eigs[1][0] + 0.2).abs() < 1.0e-10 && (eigs[1][1] + 1.5).abs() < 1.0e-10);
        assert!((eigs[2][0] + 0.2).abs() < 1.0e-10 && (eigs[2][1] - 1.5).abs() < 1.0e-10);
        assert!((eigs[3][0] + 0.5).abs() < 1.0e-10 && (eigs[3][1] - 3.0).abs() < 1.0e-10);
    }
}
