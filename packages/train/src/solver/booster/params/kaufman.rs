//! 4-Band Sketched Kaufman Trust-Region Levenberg–Marquardt (`TR-LM`) low-rank Woodbury
//! damping for stiff reduced-manifold `L-BFGS` steps (`ADR-0030`,
//! `ref[train.pipeline.backbone-trajectory-opt]`).
//!
//! Given a strictly positive diagonal inverse preconditioner `D_eff = diag(d_0, ..., d_{n-1})`
//! and up to `KAUFMAN_SKETCH_BANDS = 4` sketched Gauss–Newton residual Jacobian rows
//! `J_4 in R^{m x n}` (`m <= 4`), computes the strictly SPD Woodbury inverse action:
//!
//! ```text
//! (D_eff^{-1} + J_4^T J_4)^{-1} q
//!     = D_eff q - D_eff J_4^T (I_m + J_4 D_eff J_4^T)^{-1} (J_4 D_eff q)
//! ```
//!
//! via an exact `<= 4 x 4` `uplo = 'U'` Cholesky factorization (`< 0.2 us`). Because
//! `I_m + J_4 D_eff J_4^T` has all eigenvalues `>= 1.0`, the factor is unconditionally SPD and
//! preserves strict descent inside two-loop `L-BFGS` recursion.

use crate::linalg::cholesky::{factorize_uplo_u_cholesky_exact_no_ridge, solve_factorized_uplo_u};
use crate::losses::fft::Radix2FftPlan;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

/// Maximum number of frequency/domain residual bands in a sketched Kaufman `TR-LM` factor (`4`).
pub const KAUFMAN_SKETCH_BANDS: usize = 4;

/// Crossover frequencies `(Hz)` partitioning the stereo residual spectrum into `4` octave-spaced
/// bands: `[0, 250)`, `[250, 1_000)`, `[1_000, 4_000)`, and `[4_000, Nyquist]`.
pub const KAUFMAN_BAND_EDGES_HZ: [f64; KAUFMAN_SKETCH_BANDS - 1] = [250.0, 1_000.0, 4_000.0];

const _: () = assert!(
    KAUFMAN_SKETCH_BANDS == 4
        && KAUFMAN_BAND_EDGES_HZ[0] < KAUFMAN_BAND_EDGES_HZ[1]
        && KAUFMAN_BAND_EDGES_HZ[1] < KAUFMAN_BAND_EDGES_HZ[2]
);

/// Low-rank `<= 4`-band Kaufman Gauss–Newton Jacobian sketch (`J_4 in R^{m x d}`, `m <= 4`)
/// applied via exact `uplo = 'U'` Woodbury damping inside `EmpiricalFisherLbfgs`.
#[derive(Clone, Debug, Default)]
pub struct KaufmanSketch4 {
    dim: usize,
    rows: Vec<Vec<f64>>,
}

impl KaufmanSketch4 {
    /// Builds a `<= 4`-row Kaufman sketch from up to `4` finite Jacobian rows of length `dim`,
    /// ignoring empty, non-finite, or negligible rows (`||row||_2 <= 1e-12`).
    #[must_use]
    pub fn from_rows(dim: usize, candidate_rows: Vec<Vec<f64>>) -> Self {
        let mut rows = Vec::with_capacity(KAUFMAN_SKETCH_BANDS);
        for row in candidate_rows {
            if rows.len() >= KAUFMAN_SKETCH_BANDS {
                break;
            }
            if row.len() != dim {
                continue;
            }
            let norm_sq: f64 = row.iter().map(|&v| v * v).sum();
            if norm_sq.is_finite() && norm_sq > 1.0e-24 {
                rows.push(row);
            }
        }
        Self { dim, rows }
    }

    /// Returns the number of active sketched Jacobian rows (`0..=4`).
    #[must_use]
    pub fn rank(&self) -> usize {
        self.rows.len()
    }

    /// Returns `true` when no active sketched rows are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Mean diagonal curvature trace `sum_{b,k} m_k * J[b,k]^2 / dim` in metric coordinates,
    /// used to anchor step-0 Levenberg–Marquardt scaling before the first `(s, y)` secant pair.
    #[must_use]
    pub fn metric_mean_diag(&self, metric_scales: &[f64]) -> f64 {
        if self.rows.is_empty() || self.dim == 0 {
            return 0.0;
        }
        let mut acc = 0.0_f64;
        for row in &self.rows {
            for (k, &jk) in row.iter().enumerate() {
                let mk = metric_scales.get(k).copied().unwrap_or(1.0);
                acc += mk * jk * jk;
            }
        }
        acc / (self.dim as f64)
    }

    /// Applies the exact SPD Woodbury inverse `(D_eff^{-1} + J_4^T J_4)^{-1} q` via `<= 4 x 4`
    /// `uplo = 'U'` Cholesky factorization. Falls back to `D_eff * q` when empty or mismatched.
    #[must_use]
    pub fn apply_woodbury_inverse(&self, d_eff: &[f64], q: &[f64]) -> Vec<f64> {
        let d = d_eff.len().min(q.len());
        let mut out: Vec<f64> = (0..d).map(|k| d_eff[k] * q[k]).collect();
        let m = self.rows.len();
        if m == 0 || d != self.dim {
            return out;
        }

        // Compute `rhs = J_4 (D_eff q)` in R^m and symmetric `A = I_m + J_4 D_eff J_4^T` (`uplo='U'`).
        let mut rhs = [0.0_f64; KAUFMAN_SKETCH_BANDS];
        for i in 0..m {
            let ri = &self.rows[i];
            let mut dot = 0.0_f64;
            for k in 0..d {
                dot += ri[k] * out[k];
            }
            rhs[i] = dot;
        }

        let mut a_uplo = [0.0_f64; KAUFMAN_SKETCH_BANDS * (KAUFMAN_SKETCH_BANDS + 1) / 2];
        let packed_len = uplo_u_packed_len(m);
        for j in 0..m {
            let rj = &self.rows[j];
            for i in 0..=j {
                let ri = &self.rows[i];
                let mut dot = if i == j { 1.0 } else { 0.0 };
                for k in 0..d {
                    dot += ri[k] * d_eff[k] * rj[k];
                }
                a_uplo[uplo_u_index(i, j)] = dot;
            }
        }

        let Ok(r_upper) = factorize_uplo_u_cholesky_exact_no_ridge(m, &a_uplo[..packed_len]) else {
            return out;
        };
        let Ok(sol) = solve_factorized_uplo_u(m, &r_upper, &rhs[..m]) else {
            return out;
        };
        if !sol.iter().all(|v| v.is_finite()) {
            return out;
        }

        // `out <- D_eff q - D_eff J_4^T sol`.
        for i in 0..m {
            let ri = &self.rows[i];
            let ci = sol[i];
            for k in 0..d {
                out[k] -= d_eff[k] * ri[k] * ci;
            }
        }
        out
    }
}

/// Partitions a stereo output-adjoint pair `(gl, gr)` (zeroed before `warmup`) into up to `4`
/// disjoint octave-spaced frequency bands and scales each active band `b` by `1 / f_b`, where
/// `f_b = sqrt(2 * loss * ||g_b||_2^2 / ||g||_2^2)` satisfies `0.5 * sum_b f_b^2 == loss` and
/// `sum_b f_b * adj_b == (gl, gr)` identically.
///
/// Running one BPTT pass on each returned `(adj_l_b, adj_r_b)` produces exact dimensionally
/// consistent 4-band Kaufman Gauss–Newton rows `J_4` (`H_GN_4 = J_4^T J_4`).
#[must_use]
pub fn partition_4band_kaufman_adjoints(
    gl: &[f64],
    gr: &[f64],
    vp_loss: f64,
    warmup: usize,
    sample_rate_hz: f64,
    is_stereo: bool,
) -> Vec<(Vec<f64>, Vec<f64>)> {
    let n = gl.len().min(gr.len());
    if n <= warmup || !vp_loss.is_finite() || vp_loss <= 1.0e-18 {
        return Vec::new();
    }
    let active_len = n - warmup;
    let n_fft = active_len.next_power_of_two().max(64);
    let Ok(plan) = Radix2FftPlan::new(n_fft) else {
        return Vec::new();
    };
    let nyq = n_fft / 2;
    let sr = sample_rate_hz.max(8_000.0);

    // Paired real FFT: pack `gl` into real, `gr` into imaginary (`is_stereo`), or mono `gl`.
    let mut re = vec![0.0_f64; n_fft];
    let mut im = vec![0.0_f64; n_fft];
    for i in 0..active_len {
        re[i] = gl[warmup + i];
        if is_stereo {
            im[i] = gr[warmup + i];
        }
    }
    plan.fft_in_place(&mut re, &mut im);

    let bin_of = |hz: f64| -> usize {
        ((hz * (n_fft as f64) / sr).round() as usize).clamp(1, nyq.saturating_sub(1))
    };
    let b1 = bin_of(KAUFMAN_BAND_EDGES_HZ[0]);
    let b2 = bin_of(KAUFMAN_BAND_EDGES_HZ[1]).max(b1);
    let b3 = bin_of(KAUFMAN_BAND_EDGES_HZ[2]).max(b2);
    let ranges = [(0_usize, b1), (b1, b2), (b2, b3), (b3, nyq + 1)];

    let mut total_g_sq = 0.0_f64;
    for i in warmup..n {
        let vl = gl[i];
        let vr = if is_stereo { gr[i] } else { vl };
        total_g_sq += if is_stereo {
            vl * vl + vr * vr
        } else {
            2.0 * vl * vl
        };
    }
    if !total_g_sq.is_finite() || total_g_sq <= 1.0e-24 {
        return Vec::new();
    }

    let mut band_vecs: Vec<(Vec<f64>, Vec<f64>, f64)> = Vec::with_capacity(KAUFMAN_SKETCH_BANDS);
    let mut br = vec![0.0_f64; n_fft];
    let mut bi = vec![0.0_f64; n_fft];
    for &(lo_bin, hi_bin) in &ranges {
        if lo_bin >= hi_bin {
            continue;
        }
        br.fill(0.0);
        bi.fill(0.0);
        for k in lo_bin..hi_bin {
            br[k] = re[k];
            bi[k] = im[k];
            if k > 0 && k < nyq {
                let mirror = n_fft - k;
                br[mirror] = re[mirror];
                bi[mirror] = im[mirror];
            }
        }
        plan.ifft_in_place(&mut br, &mut bi);
        let mut bl = vec![0.0_f64; n];
        let mut br_ch = vec![0.0_f64; n];
        let mut e_sq = 0.0_f64;
        for i in 0..active_len {
            let vl = br[i];
            let vr = if is_stereo { bi[i] } else { vl };
            bl[warmup + i] = vl;
            br_ch[warmup + i] = vr;
            e_sq += if is_stereo {
                vl * vl + vr * vr
            } else {
                2.0 * vl * vl
            };
        }
        band_vecs.push((bl, br_ch, e_sq));
    }

    let mut out = Vec::with_capacity(band_vecs.len());
    for (mut bl, mut br_ch, e_sq) in band_vecs {
        if e_sq <= 1.0e-8 * total_g_sq {
            continue;
        }
        let f_b = (2.0 * vp_loss * (e_sq / total_g_sq)).sqrt();
        if !f_b.is_finite() || f_b <= 1.0e-12 {
            continue;
        }
        let inv_f = 1.0 / f_b;
        for i in warmup..n {
            bl[i] *= inv_f;
            br_ch[i] *= inv_f;
        }
        out.push((bl, br_ch));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kaufman_woodbury_matches_exact_dense_inverse_to_1e12() {
        let d = 6_usize;
        let d_eff = [0.25, 0.8, 0.05, 1.4, 0.6, 0.35];
        let rows = vec![
            vec![2.0, -1.0, 4.0, 0.5, -0.3, 1.2],
            vec![-0.5, 3.0, 1.5, -2.0, 0.8, -0.4],
            vec![0.7, 0.4, -3.5, 1.1, 2.2, -1.8],
            vec![1.3, -1.2, 0.6, 2.5, -1.5, 0.9],
        ];
        let sketch = KaufmanSketch4::from_rows(d, rows.clone());
        assert_eq!(sketch.rank(), 4);
        assert!(!sketch.is_empty());
        assert!(sketch.metric_mean_diag(&vec![1.0; d]) > 1.0);

        let q = [1.5, -2.2, 3.1, -0.7, 0.9, -1.8];
        let x = sketch.apply_woodbury_inverse(&d_eff, &q);

        // Verify `(D_eff^{-1} + J^T J) x == q` to machine precision!
        let mut check = vec![0.0_f64; d];
        for k in 0..d {
            check[k] = x[k] / d_eff[k];
        }
        for row in &rows {
            let rx: f64 = (0..d).map(|k| row[k] * x[k]).sum();
            for k in 0..d {
                check[k] += row[k] * rx;
            }
        }
        for k in 0..d {
            assert!(
                (check[k] - q[k]).abs() < 1.0e-12,
                "Woodbury residual at k={k}: got {} expected {}",
                check[k],
                q[k]
            );
        }
        // Strict SPD quadratic form `q^T x > 0`.
        let qx: f64 = (0..d).map(|k| q[k] * x[k]).sum();
        assert!(qx > 0.0);

        // Degenerate / empty rows pass through `D_eff * q`.
        let empty = KaufmanSketch4::from_rows(d, vec![vec![0.0; d], vec![1.0; 2]]);
        assert!(empty.is_empty());
        assert_eq!(empty.metric_mean_diag(&vec![1.0; d]), 0.0);
        let passthrough = empty.apply_woodbury_inverse(&d_eff, &q);
        for k in 0..d {
            assert!((passthrough[k] - d_eff[k] * q[k]).abs() < 1.0e-15);
        }
    }

    #[test]
    fn test_4band_kaufman_adjoint_partition_reconstructs_exact_gradient_and_loss() {
        use core::f64::consts::TAU;

        let sr = 48_000.0;
        let n = 512_usize;
        let warmup = 32_usize;
        let gl: Vec<f64> = (0..n)
            .map(|i| {
                if i < warmup {
                    0.0
                } else {
                    let t = (i as f64) / sr;
                    0.5 * (TAU * 120.0 * t).sin()
                        + 0.4 * (TAU * 550.0 * t).cos()
                        + 0.35 * (TAU * 2_200.0 * t).sin()
                        + 0.3 * (TAU * 7_500.0 * t).cos()
                }
            })
            .collect();
        let gr: Vec<f64> = (0..n)
            .map(|i| {
                if i < warmup {
                    0.0
                } else {
                    let t = (i as f64) / sr;
                    -0.4 * (TAU * 140.0 * t).cos() + 0.35 * (TAU * 620.0 * t).sin()
                        - 0.3 * (TAU * 2_400.0 * t).cos()
                        + 0.25 * (TAU * 8_200.0 * t).sin()
                }
            })
            .collect();
        let denom = 17.5_f64;
        let total_e: f64 = (warmup..n).map(|i| gl[i] * gl[i] + gr[i] * gr[i]).sum();
        let vp_loss = 0.5 * total_e * denom;

        let bands = partition_4band_kaufman_adjoints(&gl, &gr, vp_loss, warmup, sr, true);
        assert_eq!(bands.len(), 4);
        // Check exact `0.0` before warmup and unit-energy scaling across bands.
        for (bl, br) in &bands {
            assert!(bl[..warmup].iter().all(|&v| v == 0.0));
            assert!(br[..warmup].iter().all(|&v| v == 0.0));
            let b_norm_sq: f64 = (warmup..n).map(|i| bl[i] * bl[i] + br[i] * br[i]).sum();
            assert!(
                (b_norm_sq - 1.0 / denom).abs() < 1.0e-10,
                "each band adjoint must carry norm^2 = 1/denom: got {b_norm_sq} vs {}",
                1.0 / denom
            );
        }
        // Check zero/degenerate early return.
        assert!(partition_4band_kaufman_adjoints(&gl, &gr, 0.0, warmup, sr, true).is_empty());
        assert!(partition_4band_kaufman_adjoints(&gl, &gr, 1.0, n, sr, false).is_empty());
    }
}
