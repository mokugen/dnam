//! 7-Atom Strip-Highway reduced-manifold single-tier parameter packing/unpacking (`W_ro`, `G_di`,
//! and linear `1x` `T` reflection tap gains eliminated via `VarPro`), Krein–Cayley contractive
//! `M_0..M_4` parameterization, and Block-Diagonal Empirical-Fisher preconditioned `L-BFGS`
//! optimizer with wire-snapped Straight-Through Estimator (`STE`) polish (`ADR-0030`,
//! `ref[train.pipeline.backbone-trajectory-opt]`, `ref[train.pipeline.joint-qat-monotone-and-stat]`).

mod cayley_m;
mod manifold;

use dnam_vm::Tier;

pub use cayley_m::{
    KREIN_CAYLEY_M4_DIM, decode_contractive_m4, encode_contractive_m4, pullback_contractive_m4,
    spectral_norm_4x4,
};
pub use manifold::{pack_tier_grads, pack_tier_params, unpack_tier_params};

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

/// Block-Diagonal Empirical-Fisher preconditioned `L-BFGS` optimizer (`m = 7` history pairs)
/// operating on active reduced-manifold parameters per tier with projected box constraints.
#[derive(Clone, Debug)]
pub struct EmpiricalFisherLbfgs {
    dim: usize,
    max_hist: usize,
    s_hist: Vec<Vec<f64>>,
    y_hist: Vec<Vec<f64>>,
    rho_hist: Vec<f64>,
    fisher_ema: Vec<f64>,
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
            initialized: false,
        }
    }

    /// Clears `(s, y)` curvature history while retaining the empirical Fisher scale estimate.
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

    /// Computes a preconditioned `L-BFGS` descent direction `-H_k g_k` using two-loop recursion
    /// anchored by the empirical diagonal Fisher inverse `1 / (sqrt(fisher_ema) + 1e-4)`.
    #[must_use]
    pub fn compute_direction(&mut self, grad: &[f64]) -> Vec<f64> {
        let d = self.dim.min(grad.len());
        if !self.initialized {
            for i in 0..d {
                self.fisher_ema[i] = grad[i] * grad[i];
            }
            self.initialized = true;
        } else {
            for i in 0..d {
                let g2 = grad[i] * grad[i];
                self.fisher_ema[i] = 0.80 * self.fisher_ema[i] + 0.20 * g2;
            }
        }
        let mean_f = (self.fisher_ema[..d].iter().sum::<f64>() / (d.max(1) as f64)).max(1.0e-12);
        let damp = 0.01 * mean_f + 1.0e-8;
        let ref_scale = (mean_f + damp).sqrt();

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
        let mut r = vec![0.0_f64; d];
        if let (Some(sl), Some(yl)) = (self.s_hist.last(), self.y_hist.last()) {
            let sy: f64 = (0..d).map(|k| sl[k] * yl[k]).sum();
            let yy: f64 = (0..d).map(|k| yl[k] * yl[k]).sum();
            let gamma = if sy > 1.0e-18 && yy > 1.0e-18 {
                (sy / yy).clamp(1.0e-5, 200.0)
            } else {
                1.0
            };
            for k in 0..d {
                let rel_inv = (ref_scale / (self.fisher_ema[k] + damp).sqrt()).clamp(0.15, 6.0);
                r[k] = q[k] * gamma * rel_inv;
            }
        } else {
            for k in 0..d {
                let rel_inv = (ref_scale / (self.fisher_ema[k] + damp).sqrt()).clamp(0.15, 6.0);
                r[k] = q[k] * rel_inv;
            }
            let r_inf = r.iter().fold(0.0_f64, |mx, &v| mx.max(v.abs()));
            let scale = if r_inf > 1.0e-12 { 0.25 / r_inf } else { 0.0 };
            for v in &mut r {
                *v *= scale;
            }
        }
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
            let g_inf = grad[..d].iter().fold(0.0_f64, |mx, &v| mx.max(v.abs()));
            let scale = if g_inf > 1.0e-12 { 0.15 / g_inf } else { 0.0 };
            for k in 0..d {
                dir[k] = -grad[k] * scale;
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
}
