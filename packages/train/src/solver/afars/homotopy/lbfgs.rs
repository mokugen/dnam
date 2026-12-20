//! Trust-region-scaled L-BFGS solver with backtracking line search and automatic steepest-descent
//! restart for coupled `AFARS` curve optimization (`ADR-0030`).

use crate::error::TrainError;

const LBFGS_HISTORY: usize = 10;
const MAX_STEP_NORM: f64 = 4.0;
const MIN_STEP_SCALE: f64 = 1.0e-4;

/// Runs bounded L-BFGS with trust-span-normalized steepest descent on iteration `0` and automatic
/// curvature reset whenever search direction or backtracking stalls.
pub(super) fn run_lbfgs_coupled<F>(
    x: &mut [f64],
    lower: &[f64],
    upper: &[f64],
    spans: &[f64],
    max_iters: usize,
    mut eval_fn: F,
) -> Result<f64, TrainError>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<f64, TrainError>,
{
    let dim = x.len();
    if dim == 0 || max_iters == 0 {
        return Ok(0.0);
    }
    let mut cur_g = vec![0.0_f64; dim];
    let mut best_loss = eval_fn(x, &mut cur_g)?;
    if !best_loss.is_finite() {
        return Ok(best_loss);
    }

    let mut lbfgs_s: Vec<Vec<f64>> = Vec::with_capacity(LBFGS_HISTORY);
    let mut lbfgs_y: Vec<Vec<f64>> = Vec::with_capacity(LBFGS_HISTORY);
    let mut lbfgs_rho: Vec<f64> = Vec::with_capacity(LBFGS_HISTORY);
    let mut cand_x = vec![0.0_f64; dim];
    let mut cand_g = vec![0.0_f64; dim];

    let build_steepest = |grad: &[f64]| -> Vec<f64> {
        let mut max_gs = 1.0e-12_f64;
        for i in 0..dim {
            max_gs = max_gs.max(grad[i].abs() * spans[i]);
        }
        let scale = (0.35 / max_gs).min(2.0);
        (0..dim)
            .map(|i| -scale * spans[i] * spans[i] * grad[i])
            .collect()
    };

    for _iter in 0..max_iters {
        let g_norm: f64 = cur_g.iter().map(|&g| g * g).sum::<f64>().sqrt();
        if !g_norm.is_finite() || g_norm < 1.0e-7 {
            break;
        }
        let mut dir = if lbfgs_s.is_empty() {
            build_steepest(&cur_g)
        } else {
            let mut q = cur_g.clone();
            let m = lbfgs_s.len();
            let mut alphas = vec![0.0_f64; m];
            for k in (0..m).rev() {
                let a = lbfgs_rho[k]
                    * lbfgs_s[k]
                        .iter()
                        .zip(&q)
                        .map(|(&s, &qv)| s * qv)
                        .sum::<f64>();
                alphas[k] = a;
                for (qv, &yv) in q.iter_mut().zip(&lbfgs_y[k]) {
                    *qv -= a * yv;
                }
            }
            let last_sy = 1.0 / lbfgs_rho[m - 1];
            let last_yy = lbfgs_y[m - 1]
                .iter()
                .map(|&v| v * v)
                .sum::<f64>()
                .max(1.0e-12);
            let gamma = (last_sy / last_yy).clamp(1.0e-3, 64.0);
            let mut r: Vec<f64> = q.iter().map(|&qv| gamma * qv).collect();
            for k in 0..m {
                let beta = lbfgs_rho[k]
                    * lbfgs_y[k]
                        .iter()
                        .zip(&r)
                        .map(|(&yv, &rv)| yv * rv)
                        .sum::<f64>();
                let diff = alphas[k] - beta;
                for (rv, &sv) in r.iter_mut().zip(&lbfgs_s[k]) {
                    *rv += sv * diff;
                }
            }
            r.into_iter().map(|v| -v).collect()
        };

        let dg: f64 = dir.iter().zip(&cur_g).map(|(&d, &g)| d * g).sum();
        if !dg.is_finite() || dg >= 0.0 {
            lbfgs_s.clear();
            lbfgs_y.clear();
            lbfgs_rho.clear();
            dir = build_steepest(&cur_g);
        }
        let d_norm: f64 = dir.iter().map(|&d| d * d).sum::<f64>().sqrt();
        if d_norm > MAX_STEP_NORM && d_norm.is_finite() {
            let sc = MAX_STEP_NORM / d_norm;
            for d in &mut dir {
                *d *= sc;
            }
        }

        let mut accepted = false;
        let had_lbfgs = !lbfgs_s.is_empty();
        'search: for attempt in 0..=usize::from(had_lbfgs) {
            if attempt == 1 {
                lbfgs_s.clear();
                lbfgs_y.clear();
                lbfgs_rho.clear();
                dir = build_steepest(&cur_g);
            }
            let mut alpha = 1.0_f64;
            for _bt in 0..8 {
                for i in 0..dim {
                    cand_x[i] = (x[i] + alpha * dir[i]).clamp(lower[i], upper[i]);
                }
                cand_g.fill(0.0);
                let cand_loss = eval_fn(&cand_x, &mut cand_g)?;
                if cand_loss.is_finite() && cand_loss < best_loss {
                    let s_vec: Vec<f64> = (0..dim).map(|i| cand_x[i] - x[i]).collect();
                    let y_vec: Vec<f64> = (0..dim).map(|i| cand_g[i] - cur_g[i]).collect();
                    let sy: f64 = s_vec.iter().zip(&y_vec).map(|(&a, &b)| a * b).sum();
                    let yy: f64 = y_vec.iter().map(|&v| v * v).sum();
                    if sy > 1.0e-12 && yy > 1.0e-16 {
                        if lbfgs_s.len() >= LBFGS_HISTORY {
                            lbfgs_s.remove(0);
                            lbfgs_y.remove(0);
                            lbfgs_rho.remove(0);
                        }
                        lbfgs_s.push(s_vec);
                        lbfgs_y.push(y_vec);
                        lbfgs_rho.push(1.0 / sy);
                    }
                    x.copy_from_slice(&cand_x);
                    cur_g.copy_from_slice(&cand_g);
                    best_loss = cand_loss;
                    accepted = true;
                    break 'search;
                }
                alpha *= 0.35;
                if alpha < MIN_STEP_SCALE * 0.1 {
                    break;
                }
            }
        }
        if !accepted {
            break;
        }
    }
    Ok(best_loss)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lbfgs_coupled_minimizes_bounded_quadratic() {
        let mut x = [2.5_f64, -3.0];
        let lo = [-4.0, -4.0];
        let hi = [4.0, 4.0];
        let sp = [1.0, 1.0];
        let loss = run_lbfgs_coupled(&mut x, &lo, &hi, &sp, 16, |p, g| {
            let d0 = p[0] - 0.75;
            let d1 = p[1] + 1.25;
            g[0] = 2.0 * d0;
            g[1] = 8.0 * d1;
            Ok(d0 * d0 + 4.0 * d1 * d1)
        })
        .unwrap();
        assert!(loss < 1.0e-10, "expected convergence: loss={loss} x={x:?}");
        assert!((x[0] - 0.75).abs() < 1.0e-5);
        assert!((x[1] + 1.25).abs() < 1.0e-5);
    }
}
