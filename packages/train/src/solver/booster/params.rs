//! 7-Atom Strip-Highway reduced-manifold single-tier parameter packing/unpacking (`W_ro`, `G_di`,
//! and linear `1x` `T` reflection tap gains eliminated via `VarPro`), Krein–Cayley contractive
//! `M_0..M_4` parameterization, and Block-Diagonal Empirical-Fisher preconditioned `L-BFGS`
//! optimizer with wire-snapped Straight-Through Estimator (`STE`) polish (`ADR-0030`,
//! `ref[train.pipeline.backbone-trajectory-opt]`, `ref[train.pipeline.joint-qat-monotone-and-stat]`).

mod cayley_m;
mod kaufman;
mod manifold;

use dnam_vm::Tier;

pub use cayley_m::{
    KREIN_CAYLEY_M4_DIM, decode_contractive_m4, encode_contractive_m4, pullback_contractive_m4,
    spectral_norm_4x4,
};
pub use kaufman::{
    KAUFMAN_BAND_EDGES_HZ, KAUFMAN_SKETCH_BANDS, KaufmanSketch4, partition_4band_kaufman_adjoints,
};
pub use manifold::{
    POINCARE_H2_MAX_K, POINCARE_H2_MIN_K, SVF_K_MAX, pack_tier_grads, pack_tier_params,
    pack_tier_poincare_h0_scales, poincare_h0_scale_for_k, unpack_tier_params,
};

/// Minimum backtracking step shrink factor in safeguarded quadratic Armijo interpolation (`0.15`).
pub const ARMIJO_BACKTRACK_MIN_RATIO: f64 = 0.15;

/// Maximum backtracking step shrink factor in safeguarded quadratic Armijo interpolation (`0.65`).
pub const ARMIJO_BACKTRACK_MAX_RATIO: f64 = 0.65;

/// Fallback geometric backtracking shrink factor when curvature is non-positive or non-finite (`0.40`).
pub const ARMIJO_BACKTRACK_FALLBACK_RATIO: f64 = 0.40;

const _: () = assert!(
    ARMIJO_BACKTRACK_MIN_RATIO > 0.0
        && ARMIJO_BACKTRACK_MIN_RATIO < ARMIJO_BACKTRACK_FALLBACK_RATIO
        && ARMIJO_BACKTRACK_FALLBACK_RATIO < ARMIJO_BACKTRACK_MAX_RATIO
        && ARMIJO_BACKTRACK_MAX_RATIO < 1.0
);

/// Computes the safeguarded quadratic Armijo backtracking step length from `(f0, f_trial, g0, alpha)`:
/// `clamp(-g0 * alpha^2 / (2 * (f_trial - f0 - alpha * g0)), 0.15 * alpha, 0.65 * alpha)`,
/// falling back to `0.40 * alpha` when inputs are non-finite or curvature is non-positive.
#[must_use]
pub fn safeguarded_quadratic_armijo_step(f0: f64, f_trial: f64, g0: f64, alpha: f64) -> f64 {
    if !alpha.is_finite() || alpha <= 0.0 {
        return 0.0;
    }
    let fallback = alpha * ARMIJO_BACKTRACK_FALLBACK_RATIO;
    if !f0.is_finite() || !f_trial.is_finite() || !g0.is_finite() || g0 >= 0.0 {
        return fallback;
    }
    let denom = 2.0 * (f_trial - f0 - alpha * g0);
    if !denom.is_finite() || denom <= 1.0e-18 {
        return fallback;
    }
    let alpha_q = (-g0 * alpha * alpha) / denom;
    if !alpha_q.is_finite() {
        return fallback;
    }
    alpha_q.clamp(
        ARMIJO_BACKTRACK_MIN_RATIO * alpha,
        ARMIJO_BACKTRACK_MAX_RATIO * alpha,
    )
}

/// Active reduced-manifold parameter view for a single constructive boosting tier
/// (`Lite`, `Full`, `Pro`, or `Ultra`).
#[derive(Clone, Copy, Debug)]
pub struct TierParamMask {
    /// Active tier being optimized (`Arena 0..t-1` are strictly frozen).
    pub tier: Tier,
    /// `true` when model is stereo (`w_in_side`, `ms_couple`, and `stereo_link` unlocked).
    pub is_stereo: bool,
    /// Include active continuous-lag `[16..64]` `1x` `T` reflection delays & HF damping poles in this tier.
    pub opt_acoustic: bool,
    /// Unlock bidirectional dynamic `D_0..D_3` and `L_1..L_5.{env_w_g, env_w_k}` ballistics (`true`
    /// default; `false` locks `D_c = identity()` and `env_w_* = 0` on memoryless static circuits).
    pub opt_dynamics: bool,
    /// Minimum allowed TPT-SVF damping `k = 1 / Q` during reduced-manifold packing/unpacking
    /// (`0.05` default for resonant/LTI targets; `0.35` on non-resonant parametric `Strip 0` to
    /// prevent `Q = 20` Froissart-doublet pole-zero cancellations).
    pub min_svf_k: f64,
    /// When `true`, excludes post-clip modal stages (`stages_l[4..=5]` and `stages_m[4]`) from
    /// the nonlinear reduced manifold so single-stem `ReferencePivot` refinement preserves
    /// Pass-1 cross-stem-factored static cabinet poles while `VarPro` projects `W_ro`.
    pub lock_post_clip_tail: bool,
}

impl Default for TierParamMask {
    fn default() -> Self {
        Self {
            tier: Tier::Lite,
            is_stereo: false,
            opt_acoustic: false,
            opt_dynamics: true,
            min_svf_k: 0.05,
            lock_post_clip_tail: false,
        }
    }
}

/// Block-Diagonal Empirical-Fisher + Poincaré $\mathbb{H}^2$ preconditioned `L-BFGS` optimizer
/// (`m = 7` history pairs) with optional 4-band sketched Kaufman `TR-LM` Woodbury damping on
/// stiff curvature steps (`ADR-0030`, `ref[train.pipeline.backbone-trajectory-opt]`).
#[derive(Clone, Debug)]
pub struct EmpiricalFisherLbfgs {
    dim: usize,
    max_hist: usize,
    s_hist: Vec<Vec<f64>>,
    y_hist: Vec<Vec<f64>>,
    rho_hist: Vec<f64>,
    fisher_ema: Vec<f64>,
    poincare_h0_scales: Vec<f64>,
    lambda_tr: f64,
    kaufman: Option<KaufmanSketch4>,
    initialized: bool,
}

impl EmpiricalFisherLbfgs {
    /// Creates an Empirical-Fisher preconditioned `L-BFGS` state for `dim` active parameters.
    #[must_use]
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            max_hist: 7,
            s_hist: Vec::with_capacity(7),
            y_hist: Vec::with_capacity(7),
            rho_hist: Vec::with_capacity(7),
            fisher_ema: vec![0.0_f64; dim],
            poincare_h0_scales: vec![1.0_f64; dim],
            lambda_tr: 0.0,
            kaufman: None,
            initialized: false,
        }
    }

    /// Updates per-coordinate Poincaré $\mathbb{H}^2$ diagonal `H_0` scales
    /// (`(clamp(k, 0.05, 1 / sqrt(2)) / (1 / sqrt(2)))^2 in [0.005, 1.0]` on `log2_fc_hz` slots,
    /// `1.0` elsewhere) without altering raw Euclidean gradients or `(s, y)` secant pairs.
    pub fn set_poincare_h0_scales(&mut self, scales: &[f64]) {
        let min_s = poincare_h0_scale_for_k(POINCARE_H2_MIN_K);
        let max_s = 1.0_f64;
        for i in 0..self.dim {
            let v = scales.get(i).copied().unwrap_or(1.0);
            self.poincare_h0_scales[i] = if v.is_finite() && v > 0.0 {
                v.clamp(min_s, max_s)
            } else {
                1.0
            };
        }
    }

    /// Attaches a `<= 4`-band sketched Kaufman `TR-LM` Woodbury factor for stiff curvature steps.
    pub fn set_kaufman_sketch(&mut self, sketch: KaufmanSketch4) {
        if sketch.is_empty() {
            self.kaufman = None;
        } else {
            self.kaufman = Some(sketch);
        }
    }

    /// Clears any attached Kaufman `TR-LM` low-rank damping sketch.
    pub fn clear_kaufman_sketch(&mut self) {
        self.kaufman = None;
    }

    /// Updates adaptive Levenberg–Marquardt trust-region damping `lambda_tr` from line-search
    /// acceptance and backtrack count (`<= 1` backtracks decays `lambda_tr`; stiff backtracks
    /// `>= 4` or rejection ramp damping up to `64.0`).
    pub fn record_tr_outcome(&mut self, accepted: bool, backtracks: usize) {
        if !accepted || backtracks >= 4 {
            let next = if self.lambda_tr < 0.05 {
                0.25
            } else {
                self.lambda_tr * 2.0
            };
            self.lambda_tr = next.min(64.0);
        } else if backtracks <= 1 {
            self.lambda_tr *= 0.5;
            if self.lambda_tr < 1.0e-3 {
                self.lambda_tr = 0.0;
            }
        }
    }

    /// Returns the current adaptive trust-region damping scalar `lambda_tr >= 0.0`.
    #[must_use]
    pub fn lambda_tr(&self) -> f64 {
        self.lambda_tr
    }

    /// Clears `(s, y)` curvature history while retaining the empirical Fisher scale estimate
    /// and Poincaré `H_0` diagonal scales.
    pub fn reset_history(&mut self) {
        self.s_hist.clear();
        self.y_hist.clear();
        self.rho_hist.clear();
    }

    /// Returns the number of currently stored `(s, y)` `L-BFGS` secant pairs (`0..=7`).
    #[must_use]
    pub fn history_len(&self) -> usize {
        self.s_hist.len()
    }

    #[inline]
    fn poincare_scale(&self, k: usize) -> f64 {
        self.poincare_h0_scales.get(k).copied().unwrap_or(1.0)
    }

    /// Computes a preconditioned `L-BFGS` descent direction `-H_k g_k` using two-loop recursion
    /// anchored by the Poincaré $\mathbb{H}^2$ + Empirical-Fisher diagonal `H_0` preconditioner
    /// and optional 4-band sketched Kaufman `TR-LM` Woodbury damping.
    #[must_use]
    pub fn compute_direction(&mut self, grad: &[f64]) -> Vec<f64> {
        let d = self.dim.min(grad.len());
        // Track empirical Fisher in metric-preconditioned coordinates `m_k * g_k^2` so analytical
        // Poincaré `1 / k^2` curvature on high-Q SVF poles is not double-counted by `fisher_ema`.
        if !self.initialized {
            for i in 0..d {
                let mk = self.poincare_scale(i);
                self.fisher_ema[i] = mk * grad[i] * grad[i];
            }
            self.initialized = true;
        } else {
            for i in 0..d {
                let mk = self.poincare_scale(i);
                let g2 = mk * grad[i] * grad[i];
                self.fisher_ema[i] = 0.80 * self.fisher_ema[i] + 0.20 * g2;
            }
        }
        let mean_f = (self.fisher_ema[..d].iter().sum::<f64>() / (d.max(1) as f64)).max(1.0e-12);
        let damp = 0.01 * mean_f + 1.0e-8;
        let ref_scale = (mean_f + damp).sqrt();
        // Gate trust-region `tr_inv` damping strictly on an active Kaufman sketch so unsketched
        // L-BFGS / STE steps retain exact metric Barzilai–Borwein scaling (`(s^T y)/(y^T M y)`).
        let tr_inv = if self.kaufman.is_some() {
            1.0 / (1.0 + self.lambda_tr.max(0.0))
        } else {
            1.0
        };

        let mut d_base = vec![0.0_f64; d];
        for k in 0..d {
            let rel_inv = (ref_scale / (self.fisher_ema[k] + damp).sqrt()).clamp(0.15, 6.0);
            d_base[k] = self.poincare_scale(k) * rel_inv * tr_inv;
        }

        let mut q = grad[..d].to_vec();
        let m = self.s_hist.len();
        let mut alphas = vec![0.0_f64; m];
        for i in (0..m).rev() {
            let dot: f64 = (0..d).map(|k| self.s_hist[i][k] * q[k]).sum();
            let a = self.rho_hist[i] * dot;
            alphas[i] = a;
            for k in 0..d {
                q[k] -= a * self.y_hist[i][k];
            }
        }

        let mut r = if let (Some(sl), Some(yl)) = (self.s_hist.last(), self.y_hist.last()) {
            let sy: f64 = (0..d).map(|k| sl[k] * yl[k]).sum();
            // Metric-invariant Barzilai–Borwein scaling `gamma = (s^T y) / (y^T M y)`:
            // preserves exact `H_0 = gamma * M` on Poincaré-conditioned high-Q SVF poles
            // (`M in [0.0025, 1.0]`) while reducing `0-ULP` identically to `s^T y / y^T y` when
            // `M = I` (`k >= 1.0` or unconditioned callers).
            let ymy: f64 = (0..d).map(|k| yl[k] * yl[k] * self.poincare_scale(k)).sum();
            let gamma = if sy > 1.0e-18 && ymy > 1.0e-18 {
                (sy / ymy).clamp(1.0e-5, 200.0)
            } else {
                1.0
            };
            let d_eff: Vec<f64> = d_base.iter().map(|&dk| dk * gamma).collect();
            if let Some(ref kauf) = self.kaufman {
                kauf.apply_woodbury_inverse(&d_eff, &q)
            } else {
                (0..d).map(|k| q[k] * d_eff[k]).collect()
            }
        } else if let Some(ref kauf) = self.kaufman {
            let j_mean = kauf
                .metric_mean_diag(&self.poincare_h0_scales[..d])
                .max(1.0e-12);
            let lm_scale = 1.0 / (j_mean * self.lambda_tr.max(0.05));
            let d_eff: Vec<f64> = d_base.iter().map(|&dk| dk * lm_scale).collect();
            kauf.apply_woodbury_inverse(&d_eff, &q)
        } else {
            let mut r0: Vec<f64> = (0..d).map(|k| q[k] * d_base[k]).collect();
            let r_inf = r0.iter().fold(0.0_f64, |mx, &v| mx.max(v.abs()));
            let scale = if r_inf > 1.0e-12 {
                (0.25 * tr_inv) / r_inf
            } else {
                0.0
            };
            for v in &mut r0 {
                *v *= scale;
            }
            r0
        };

        for i in 0..m {
            let dot: f64 = (0..d).map(|k| self.y_hist[i][k] * r[k]).sum();
            let beta = self.rho_hist[i] * dot;
            let diff = alphas[i] - beta;
            for k in 0..d {
                r[k] += self.s_hist[i][k] * diff;
            }
        }
        let mut dir: Vec<f64> = r.into_iter().map(|v| -v).collect();
        let gd: f64 = (0..d).map(|k| grad[k] * dir[k]).sum();
        if !gd.is_finite() || gd >= 0.0 {
            self.reset_history();
            let r_inf = (0..d)
                .map(|k| (grad[k] * self.poincare_scale(k)).abs())
                .fold(0.0_f64, f64::max);
            let scale = if r_inf > 1.0e-12 { 0.15 / r_inf } else { 0.0 };
            for k in 0..d {
                dir[k] = -grad[k] * self.poincare_scale(k) * scale;
            }
        }
        let max_d = dir.iter().fold(0.0_f64, |mx, &v| mx.max(v.abs()));
        if max_d > 0.75 {
            let s = 0.75 / max_d;
            for v in &mut dir {
                *v *= s;
            }
        }
        dir
    }

    /// Appends curvature pair `(s = x_new - x_old, y = g_new - g_old)` if `s^T y > 0`.
    pub fn record_curvature(&mut self, s: Vec<f64>, y: Vec<f64>) {
        let d = self.dim.min(s.len()).min(y.len());
        let sy: f64 = (0..d).map(|k| s[k] * y[k]).sum();
        let yy: f64 = (0..d).map(|k| y[k] * y[k]).sum();
        if sy > 1.0e-12 * yy.sqrt().max(1.0e-12) && sy.is_finite() {
            if self.s_hist.len() == self.max_hist {
                self.s_hist.remove(0);
                self.y_hist.remove(0);
                self.rho_hist.remove(0);
            }
            self.s_hist.push(s);
            self.y_hist.push(y);
            self.rho_hist.push(1.0 / sy);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::solver::eval::SonaV5EvalGrads;
    use crate::solver::model::{SonaV5ModelF64, SparseErTapF64};

    use super::*;

    #[test]
    fn test_reduced_manifold_pack_unpack_eliminates_w_ro_and_preserves_l0_causal_zero() {
        let mut model = SonaV5ModelF64::new(48_000.0);
        model.strips[0].w_ro_lr[0][3] = 0.77;
        model.strips[0].w_ro_lr[1][3] = -0.44;
        model.g_di_lr = [0.33, -0.22];
        model.strips[0].stages_l[0].env_w_g = [0.9; 4];
        model.strips[0].stages_l[0].env_w_k = [0.9; 4];
        model.pooled_p.crossbar_op_gains[0] = 0.5;
        model.pooled_p.phasor_freq_hz[0] = 5.0;
        model.t_reflections[0] = SparseErTapF64 {
            delay_samples_48k: 144.0,
            gain_l: 0.15,
            gain_r: -0.12,
            damp_log2_fc_hz: 11.5,
        };
        let mut grads = SonaV5EvalGrads::default();
        grads.t_reflections[0].delay_samples_48k = 0.02;
        grads.t_reflections[0].damp_log2_fc_hz = -0.01;

        for is_stereo in [false, true] {
            let mask = TierParamMask {
                tier: Tier::Lite,
                is_stereo,
                opt_acoustic: true,
                opt_dynamics: true,
                min_svf_k: 0.05,
                lock_post_clip_tail: false,
            };
            let (mut x, lo, hi) = pack_tier_params(&model, mask);
            let g = pack_tier_grads(&model, &grads, mask);
            assert_eq!(x.len(), g.len());
            for k in 0..x.len() {
                assert!(x[k] >= lo[k] - 1.0e-12 && x[k] <= hi[k] + 1.0e-12);
                x[k] = (x[k] + 0.01).clamp(lo[k], hi[k]);
            }
            let mut m2 = model.clone();
            m2.strips[0].w_ro_lr = [[0.0; 28]; 2];
            m2.g_di_lr = [0.0; 2];
            m2.t_reflections[0].gain_l = 0.0;
            unpack_tier_params(&mut m2, mask, &x);
            // Confirm W_ro, G_di, and ER tap gains are strictly excluded from reduced-manifold L-BFGS!
            assert_eq!(m2.strips[0].w_ro_lr, [[0.0; 28]; 2]);
            assert_eq!(m2.g_di_lr, [0.0; 2]);
            assert_eq!(m2.t_reflections[0].gain_l, 0.0);
            // Confirm L_0 causal env_w_* == 0.0 invariant is strictly enforced!
            assert_eq!(m2.strips[0].stages_l[0].env_w_g, [0.0; 4]);
            assert_eq!(m2.strips[0].stages_l[0].env_w_k, [0.0; 4]);

            let (x2, _, _) = pack_tier_params(&m2, mask);
            for (k, (&a, &b)) in x.iter().zip(&x2).enumerate() {
                assert!(
                    (a - b).abs() < 1.0e-10,
                    "is_stereo={is_stereo} roundtrip diff at k={k}: {a} vs {b}"
                );
            }
        }

        let mut opt = EmpiricalFisherLbfgs::new(4);
        let d0 = opt.compute_direction(&[10.0, -5.0, 2.0, -1.0]);
        assert!(d0.iter().all(|v| v.is_finite() && v.abs() <= 0.75 + 1e-12));
        for i in 0..9 {
            let s = vec![0.1 + 0.01 * (i as f64); 4];
            let y = vec![0.5 + 0.02 * (i as f64); 4];
            opt.record_curvature(s, y);
            let d = opt.compute_direction(&[100.0, -80.0, 60.0, -40.0]);
            assert!(d.iter().all(|v| v.is_finite() && v.abs() <= 0.75 + 1e-12));
        }
        opt.reset_history();
        opt.s_hist.push(vec![1.0; 4]);
        opt.y_hist.push(vec![0.0; 4]);
        opt.rho_hist.push(-10.0);
        let d_fb = opt.compute_direction(&[1.0, 1.0, 1.0, 1.0]);
        assert!(d_fb[0] < 0.0);
        // Non-descent curvature (`cur_grad . dir >= 0`) must clear corrupted history automatically.
        assert_eq!(opt.history_len(), 0);

        // Parabolic Armijo hits exact quadratic valley `f(a) = (a - 0.35)^2` in 1 interpolation step.
        let f0 = 0.35_f64.powi(2);
        let g0 = -2.0 * 0.35;
        let f1 = (1.0 - 0.35_f64).powi(2);
        let a_next = safeguarded_quadratic_armijo_step(f0, f1, g0, 1.0);
        assert!(
            (a_next - 0.35).abs() < 1.0e-12,
            "expected exact quadratic minimizer 0.35, got {a_next}"
        );
        // Safeguard clamps steep overshoots to `[0.15, 0.65] * alpha` and falls back to `0.40 * alpha`.
        assert!((safeguarded_quadratic_armijo_step(1.0, 1.0e6, -1.0, 1.0) - 0.15).abs() < 1.0e-12);
        assert!(
            (safeguarded_quadratic_armijo_step(1.0, 1.1, -1.0, 1.0) - 0.454_545_454_545).abs()
                < 1.0e-9
        );
        assert!((safeguarded_quadratic_armijo_step(1.0, 0.1, -1.0, 1.0) - 0.65).abs() < 1.0e-12);
        assert!(
            (safeguarded_quadratic_armijo_step(1.0, f64::NAN, -1.0, 1.0) - 0.40).abs() < 1.0e-12
        );
        assert_eq!(safeguarded_quadratic_armijo_step(1.0, 2.0, -1.0, 0.0), 0.0);
    }

    #[test]
    fn test_poincare_h2_preconditioning_converges_in_under_one_third_steps_at_q20() {
        // Mixed-Q (`Q = 20` sharp resonances `k = 0.05` + broad `Q = 0.7` poles `k = 1.4`, plus
        // tap gains -> `dim = 18 > m = 7` L-BFGS history) using the exact `manifold.rs` transforms
        // (`tanh` box on `log2_fc_hz` + `LogBox` `eta = ln k` + `tanh` box on gain), comparing
        // Poincaré `H^2` `H_0` preconditioning (`m_fc = clamp(k, 0.05, 2.0)^2`) against
        // unpreconditioned `EmpiricalFisherLbfgs`.
        use core::f64::consts::PI;

        use crate::solver::model::{MAX_LOG2_FC_HZ, MIN_LOG2_FC_HZ};

        let sr = 48_000.0_f64;
        let n_bins = 128_usize;
        let freqs: Vec<f64> = (0..n_bins)
            .map(|b| 80.0 * (12_000.0 / 80.0_f64).powf((b as f64) / ((n_bins - 1) as f64)))
            .collect();
        let target_fc = [180.0_f64, 420.0, 900.0, 1_650.0, 3_400.0, 6_200.0];
        let target_k = [1.40_f64, 0.05, 1.25, 0.05, 0.05, 1.35];
        let target_g = [0.85_f64, 1.10, -0.75, 1.05, -0.95, 0.80];

        let init_fc = [235.0_f64, 452.0, 710.0, 1_535.0, 3_660.0, 4_950.0];
        let init_k = [0.85_f64, 0.09, 0.75, 0.085, 0.095, 0.80];
        let init_g = [0.55_f64, 0.70, -0.45, 0.65, -0.60, 0.50];

        let tanh_lim = 6.5_f64;
        let encode_tanh = |v: f64, lo: f64, hi: f64| -> f64 {
            let mid = 0.5 * (lo + hi);
            let half = 0.5 * (hi - lo);
            let tl = tanh_lim.tanh();
            ((v - mid) / half).clamp(-tl, tl).atanh()
        };
        let decode_tanh = |u: f64, lo: f64, hi: f64| -> f64 {
            0.5 * (lo + hi) + 0.5 * (hi - lo) * u.clamp(-tanh_lim, tanh_lim).tanh()
        };

        let eval_svf_bp = |u_fc: f64, eta: f64, u_g: f64, w_b: f64| -> (f64, f64) {
            let fc = decode_tanh(u_fc, MIN_LOG2_FC_HZ, MAX_LOG2_FC_HZ).exp2();
            let k = eta.exp().clamp(0.05, 4.0);
            let gain = decode_tanh(u_g, -4.0, 4.0);
            let g = (PI * fc / sr).tan();
            let num_im = gain * k * g * w_b;
            let den_re = g * g - w_b * w_b;
            let den_im = k * g * w_b;
            let d2 = (den_re * den_re + den_im * den_im).max(1.0e-24);
            (num_im * den_im / d2, num_im * den_re / d2)
        };

        let n_poles = 6_usize;
        let dim = 3 * n_poles;
        let mut x_tgt = vec![0.0_f64; dim];
        let mut x0 = vec![0.0_f64; dim];
        let mut lo = vec![0.0_f64; dim];
        let mut hi = vec![0.0_f64; dim];
        for p in 0..n_poles {
            x_tgt[3 * p] = encode_tanh(target_fc[p].log2(), MIN_LOG2_FC_HZ, MAX_LOG2_FC_HZ);
            x_tgt[3 * p + 1] = target_k[p].ln();
            x_tgt[3 * p + 2] = encode_tanh(target_g[p], -4.0, 4.0);

            x0[3 * p] = encode_tanh(init_fc[p].log2(), MIN_LOG2_FC_HZ, MAX_LOG2_FC_HZ);
            x0[3 * p + 1] = init_k[p].ln();
            x0[3 * p + 2] = encode_tanh(init_g[p], -4.0, 4.0);

            lo[3 * p] = -tanh_lim;
            hi[3 * p] = tanh_lim;
            lo[3 * p + 1] = 0.05_f64.ln();
            hi[3 * p + 1] = 4.0_f64.ln();
            lo[3 * p + 2] = -tanh_lim;
            hi[3 * p + 2] = tanh_lim;
        }

        let w_bins: Vec<f64> = freqs.iter().map(|&f| (PI * f / sr).tan()).collect();
        let mut tgt_re = vec![0.0_f64; n_bins];
        let mut tgt_im = vec![0.0_f64; n_bins];
        for (bi, &wb) in w_bins.iter().enumerate() {
            for p in 0..n_poles {
                let (hr, hi_im) = eval_svf_bp(x_tgt[3 * p], x_tgt[3 * p + 1], x_tgt[3 * p + 2], wb);
                tgt_re[bi] += hr;
                tgt_im[bi] += hi_im;
            }
        }

        let eval_loss = |x: &[f64]| -> f64 {
            let mut loss = 0.0_f64;
            for (bi, &wb) in w_bins.iter().enumerate() {
                let mut re = 0.0_f64;
                let mut im = 0.0_f64;
                for p in 0..n_poles {
                    let (hr, hi_im) = eval_svf_bp(x[3 * p], x[3 * p + 1], x[3 * p + 2], wb);
                    re += hr;
                    im += hi_im;
                }
                let dr = re - tgt_re[bi];
                let di = im - tgt_im[bi];
                loss += 0.5 * (dr * dr + di * di);
            }
            loss
        };
        let eval_grad = |x: &[f64]| -> Vec<f64> {
            let eps = 1.0e-6;
            let mut g = vec![0.0_f64; x.len()];
            for i in 0..x.len() {
                let mut xp = x.to_vec();
                let mut xm = x.to_vec();
                xp[i] += eps;
                xm[i] -= eps;
                g[i] = (eval_loss(&xp) - eval_loss(&xm)) / (2.0 * eps);
            }
            g
        };

        let f_init = eval_loss(&x0);
        let run_solver = |use_poincare: bool| -> (usize, f64) {
            let mut opt = EmpiricalFisherLbfgs::new(dim);
            let mut x = x0.clone();
            let mut f = f_init;
            let mut g = eval_grad(&x);
            for step in 1..=120 {
                if use_poincare {
                    let mut scales = vec![1.0_f64; dim];
                    for p in 0..n_poles {
                        scales[3 * p] = poincare_h0_scale_for_k(x[3 * p + 1].exp());
                    }
                    opt.set_poincare_h0_scales(&scales);
                }
                let dir = opt.compute_direction(&g);
                let mut alpha = 1.0_f64;
                let mut x_next = vec![0.0_f64; dim];
                let mut accepted = false;
                for _ls in 0..10 {
                    for i in 0..dim {
                        x_next[i] = (x[i] + alpha * dir[i]).clamp(lo[i], hi[i]);
                    }
                    let f_tr = eval_loss(&x_next);
                    if f_tr < f {
                        let g_tr = eval_grad(&x_next);
                        let s: Vec<f64> = (0..dim).map(|i| x_next[i] - x[i]).collect();
                        let y: Vec<f64> = (0..dim).map(|i| g_tr[i] - g[i]).collect();
                        opt.record_curvature(s, y);
                        x = x_next;
                        f = f_tr;
                        g = g_tr;
                        accepted = true;
                        break;
                    }
                    let g0_eff = if alpha > 0.0 {
                        (0..dim).map(|i| g[i] * (x_next[i] - x[i])).sum::<f64>() / alpha
                    } else {
                        0.0
                    };
                    alpha = safeguarded_quadratic_armijo_step(f, f_tr, g0_eff, alpha);
                }
                if !accepted {
                    opt.reset_history();
                    continue;
                }
                if f <= 1.0e-3 * f_init {
                    return (step, f);
                }
            }
            (120, f)
        };

        let (steps_plain, loss_plain) = run_solver(false);
        let (steps_poincare, loss_poincare) = run_solver(true);
        assert!(
            steps_poincare * 3 < steps_plain && loss_poincare <= 1.0e-3 * f_init,
            "Poincare H^2 preconditioning must converge in < 1/3 steps at Q=20: poincare={steps_poincare} (loss={loss_poincare:.3e}) plain={steps_plain} (loss={loss_plain:.3e})"
        );
    }

    #[test]
    fn test_kaufman_tr_lm_damping_handles_stiff_curvature_steps_cleanly() {
        let dim = 6_usize;
        let mut opt = EmpiricalFisherLbfgs::new(dim);
        opt.set_poincare_h0_scales(&[0.0025, 1.0, 0.04, 1.0, f64::NAN, 9.0]);
        assert_eq!(opt.lambda_tr(), 0.0);
        opt.record_tr_outcome(false, 4);
        assert!(opt.lambda_tr() >= 0.25);
        opt.record_tr_outcome(true, 4);
        assert!(opt.lambda_tr() >= 0.5);

        let rows = vec![
            vec![12.0, 0.5, -1.0, 0.2, 0.1, -0.3],
            vec![-0.4, 8.0, 6.0, -0.5, 0.2, 0.4],
            vec![0.2, -0.3, 1.5, 9.0, -0.6, 0.2],
            vec![-0.1, 0.2, -0.4, 0.3, 7.0, 5.0],
        ];
        opt.set_kaufman_sketch(KaufmanSketch4::from_rows(dim, rows));
        let g0 = [4.0, -3.0, 2.5, -1.8, 1.2, -0.9];
        let d0 = opt.compute_direction(&g0);
        let gd0: f64 = (0..dim).map(|k| g0[k] * d0[k]).sum();
        assert!(
            gd0 < 0.0
                && d0
                    .iter()
                    .all(|v| v.is_finite() && v.abs() <= 0.75 + 1.0e-12)
        );

        // Record curvature and verify Kaufman Woodbury remains strictly descending at m >= 1.
        opt.record_curvature(vec![0.05; dim], vec![1.2, 0.8, 0.9, 1.1, 0.7, 0.6]);
        let d1 = opt.compute_direction(&g0);
        let gd1: f64 = (0..dim).map(|k| g0[k] * d1[k]).sum();
        assert!(
            gd1 < 0.0
                && d1
                    .iter()
                    .all(|v| v.is_finite() && v.abs() <= 0.75 + 1.0e-12)
        );

        // Clean accepted steps decay lambda_tr back down to 0.0; empty sketch clears kaufman.
        for _ in 0..16 {
            opt.record_tr_outcome(true, 0);
        }
        assert_eq!(opt.lambda_tr(), 0.0);
        opt.set_kaufman_sketch(KaufmanSketch4::default());
        opt.clear_kaufman_sketch();
    }

    #[test]
    fn test_asymmetric_tau_atk_rel_pair_preserves_roundtrip_poincare_and_central_fd() {
        use crate::solver::eval::{
            SonaV5EvalConfig, eval_v5_model_chunked_bptt, eval_v5_model_forward,
        };
        use core::f64::consts::TAU;

        let sr = 48_000.0;
        let n = 192;
        let in_l: Vec<f64> = (0..n)
            .map(|i| {
                let env = if i < 96 { 0.75 } else { 0.12 };
                env * (TAU * 280.0 * (i as f64) / sr).sin()
            })
            .collect();
        let adj_l: Vec<f64> = (0..n).map(|i| 0.5 * ((i as f64) * 0.17).sin()).collect();

        let mut model = SonaV5ModelF64::new(sr);
        model.oversample_factor = 1;
        model.strips[0].w_in_mid = [0.8, 0.7, 0.6, 0.5];
        model.strips[0].w_ro_lr[0][16..20].copy_from_slice(&[0.45, -0.35, 0.40, -0.30]);
        model.strips[0].w_ro_lr[1][16..20].copy_from_slice(&[0.45, -0.35, 0.40, -0.30]);
        model.strips[0].stages_d[0].tau_atk_inv_hz = [600.0, 220.0, 90.0, 40.0];
        model.strips[0].stages_d[0].tau_rel_inv_hz = [30.0, 12.0, 5.0, 1.5];
        model.strips[0].stages_d[0].beta_rect = [0.9; 4];
        model.strips[0].stages_d[0].vca_theta_lin = [1.0e-4; 4];
        model.strips[0].stages_d[0].vca_c_knee = [0.08; 4];
        model.strips[0].stages_d[0].vca_l_scale = [-4.0; 4];
        model.strips[0].stages_d[0].vca_slope = [0.6; 4];

        let mask = TierParamMask {
            tier: Tier::Lite,
            is_stereo: false,
            opt_acoustic: false,
            opt_dynamics: true,
            min_svf_k: 0.05,
            lock_post_clip_tail: false,
        };
        let (x, lo, hi) = pack_tier_params(&model, mask);
        let h0 = pack_tier_poincare_h0_scales(&model, mask);
        assert_eq!(x.len(), h0.len());
        let mut rt = model.clone();
        unpack_tier_params(&mut rt, mask, &x);
        for l in 0..4 {
            assert!(
                (rt.strips[0].stages_d[0].tau_atk_inv_hz[l]
                    - model.strips[0].stages_d[0].tau_atk_inv_hz[l])
                    .abs()
                    < 1.0e-10
            );
            assert!(
                (rt.strips[0].stages_d[0].tau_rel_inv_hz[l]
                    - model.strips[0].stages_d[0].tau_rel_inv_hz[l])
                    .abs()
                    < 1.0e-10
            );
        }
        // Lower-bound corner keeps both rates strictly positive (no asymmetric->symmetric flip).
        let mut m_lo = model.clone();
        unpack_tier_params(&mut m_lo, mask, &lo);
        let (x_lo_rt, _, _) = pack_tier_params(&m_lo, mask);
        assert_eq!(x_lo_rt.len(), x.len());
        for l in 0..4 {
            assert!(m_lo.strips[0].stages_d[0].tau_atk_inv_hz[l] > 0.0);
            assert!(m_lo.strips[0].stages_d[0].tau_rel_inv_hz[l] > 0.0);
        }

        let cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        let bptt = eval_v5_model_chunked_bptt(&rt, &in_l, &in_l, &adj_l, &adj_l, &cfg).unwrap();
        let ana = pack_tier_grads(&rt, &bptt.grads, mask);
        assert_eq!(ana.len(), x.len());
        // Strip 0 mono without has_p: w_in(4) + L_0(20) + L_1..L_4(112) + L_5(16) + M_0..M_4(80) = 232.
        let d0_off = 232_usize;
        let eps = 5.0e-6;
        for slot in [0_usize, 1, 10, 11] {
            let k = d0_off + slot;
            assert!(x[k] > lo[k] && x[k] < hi[k]);
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[k] += eps;
            xm[k] -= eps;
            let mut mp = rt.clone();
            let mut mm = rt.clone();
            unpack_tier_params(&mut mp, mask, &xp);
            unpack_tier_params(&mut mm, mask, &xm);
            let fp = eval_v5_model_forward(&mp, &in_l, &in_l, &cfg).unwrap();
            let fm = eval_v5_model_forward(&mm, &in_l, &in_l, &cfg).unwrap();
            let fd: f64 = (0..n)
                .map(|i| (fp.out_l[i] - fm.out_l[i]) * 2.0 * adj_l[i])
                .sum::<f64>()
                / (2.0 * eps);
            let rel = (ana[k] - fd).abs() / ana[k].abs().max(fd.abs()).max(1.0e-3);
            assert!(
                rel < 1.0e-6,
                "asym D_0 slot {slot} FD mismatch: ana={:.10e} fd={:.10e} rel={rel:.3e}",
                ana[k],
                fd
            );
        }
    }
}
