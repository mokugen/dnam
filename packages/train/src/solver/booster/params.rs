//! Single-tier active parameter packing/unpacking (`160..320` active parameters per tier) and
//! Block-Diagonal Empirical-Fisher preconditioned `L-BFGS` optimizer with wire-snapped
//! Straight-Through Estimator (`STE`) polish (`ADR-0030`, `ref[train.pipeline.joint-qat-monotone-and-stat]`).

mod cayley_m;

use dnam_kernels::{
    L_MODAL_MAX_K, L_MODAL_MIN_K, MAX_LTV_TPT_K_BASE, MAX_SHAPE_S_DRIVE, MAX_SHAPE_S_G_EVEN,
    SONA_V5_CELLS_PER_STRIP, SONA_V5_FEATURES_PER_STRIP, SONA_V5_STAGES_L,
};
use dnam_vm::Tier;

pub use cayley_m::{
    KREIN_CAYLEY_M4_DIM, decode_contractive_m4, encode_contractive_m4, pullback_contractive_m4,
    spectral_norm_4x4,
};

use crate::solver::eval::SonaV5EvalGrads;
use crate::solver::model::{MAX_LOG2_FC_HZ, MIN_LOG2_FC_HZ, SonaV5ModelF64};

use super::wire_snap::{
    tier_new_er_range, tier_new_l_modal_range, tier_new_strip_range, tier_new_t_dense_range,
};

/// Active parameter view for a single constructive boosting tier (`Lite`, `Full`, `Pro`, or `Ultra`).
#[derive(Clone, Copy, Debug)]
pub struct TierParamMask {
    /// Active tier being optimized (`Arena 0..t-1` are strictly frozen).
    pub tier: Tier,
    /// `true` when model is stereo (`w_in_side` and Right weights optimized separately).
    pub is_stereo: bool,
    /// Include `Node 2` acoustic delta parameters (`T_dense`, `L_modal`, `T_sparse_ER`) in this tier.
    pub opt_acoustic: bool,
}

/// Packs active single-tier parameters (`theta`) and box bounds `(lo, hi)` from `model`.
#[must_use]
pub fn pack_tier_params(
    model: &SonaV5ModelF64,
    mask: TierParamMask,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut x = Vec::with_capacity(384);
    let mut lo = Vec::with_capacity(384);
    let mut hi = Vec::with_capacity(384);
    let mut push = |v: f64, l: f64, h: f64| {
        x.push(v.clamp(l, h));
        lo.push(l);
        hi.push(h);
    };

    for s in tier_new_strip_range(mask.tier) {
        let st = &model.strips[s];
        for l in 0..4 {
            push(st.w_in_mid[l], -4.0, 4.0);
        }
        if mask.is_stereo {
            for l in 0..4 {
                push(st.w_in_side[l], -4.0, 4.0);
            }
        }
        for i in 0..SONA_V5_STAGES_L {
            for l in 0..4 {
                push(st.stages_l[i].log2_fc_hz[l], MIN_LOG2_FC_HZ, MAX_LOG2_FC_HZ);
                push(st.stages_l[i].k[l], 0.08, f64::from(MAX_LTV_TPT_K_BASE));
            }
            if i < SONA_V5_CELLS_PER_STRIP {
                for l in 0..4 {
                    push(st.stages_l[i].c_u[l], -4.0, 4.0);
                    push(st.stages_l[i].c_lp[l], -4.0, 4.0);
                    push(st.stages_l[i].c_bp[l], -4.0, 4.0);
                }
            }
        }
        for c in 0..SONA_V5_CELLS_PER_STRIP {
            for l in 0..4 {
                push(st.stages_d[c].vca_b_makeup[l], -4.0, 4.0);
                push(
                    st.stages_s[c].drive[l],
                    0.0,
                    f64::from(MAX_SHAPE_S_DRIVE).min(12.0),
                );
                push(
                    st.stages_s[c].g_even[l],
                    -f64::from(MAX_SHAPE_S_G_EVEN),
                    f64::from(MAX_SHAPE_S_G_EVEN),
                );
                push(st.stages_s[c].wf_mix[l], 0.0, 1.0);
                push(st.stages_s[c].lin_mix[l], 0.0, 1.0);
            }
        }
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            push(st.w_ro_lr[0][f], -16.0, 16.0);
        }
        if mask.is_stereo {
            for f in 0..SONA_V5_FEATURES_PER_STRIP {
                push(st.w_ro_lr[1][f], -16.0, 16.0);
            }
        }
    }

    if mask.tier == Tier::Lite {
        push(model.g_di_lr[0], -4.0, 4.0);
        if mask.is_stereo {
            push(model.g_di_lr[1], -4.0, 4.0);
        }
    }

    if mask.opt_acoustic {
        for k in tier_new_t_dense_range(mask.tier) {
            push(model.t_dense_l[k], -2.0, 2.0);
            if mask.is_stereo {
                push(model.t_dense_r[k], -2.0, 2.0);
            }
        }
        for m in tier_new_l_modal_range(mask.tier) {
            let b = &model.l_modal[m];
            push(b.log2_fc_hz, MIN_LOG2_FC_HZ, MAX_LOG2_FC_HZ);
            push(b.k, f64::from(L_MODAL_MIN_K), f64::from(L_MODAL_MAX_K));
            push(b.w_lp_l, -8.0, 8.0);
            push(b.w_bp_l, -8.0, 8.0);
            if mask.is_stereo {
                push(b.w_lp_r, -8.0, 8.0);
                push(b.w_bp_r, -8.0, 8.0);
            }
        }
        for r in tier_new_er_range(mask.tier) {
            let tap = &model.t_sparse_er[r];
            if tap.delay_samples_48k > 0.0 {
                push(tap.gain_l, -2.0, 2.0);
                if mask.is_stereo {
                    push(tap.gain_r, -2.0, 2.0);
                }
            }
        }
    }

    (x, lo, hi)
}

/// Unpacks `x` back into `model` (touching strictly `mask.tier`'s owned parameters).
pub fn unpack_tier_params(model: &mut SonaV5ModelF64, mask: TierParamMask, x: &[f64]) {
    let mut idx = 0_usize;
    let mut next = || {
        let v = x[idx];
        idx += 1;
        v
    };

    for s in tier_new_strip_range(mask.tier) {
        let st = &mut model.strips[s];
        for l in 0..4 {
            st.w_in_mid[l] = next();
        }
        if mask.is_stereo {
            for l in 0..4 {
                st.w_in_side[l] = next();
            }
        } else {
            st.w_in_side = st.w_in_mid;
        }
        for i in 0..SONA_V5_STAGES_L {
            for l in 0..4 {
                st.stages_l[i].log2_fc_hz[l] = next();
                st.stages_l[i].k[l] = next();
            }
            if i < SONA_V5_CELLS_PER_STRIP {
                for l in 0..4 {
                    st.stages_l[i].c_u[l] = next();
                    st.stages_l[i].c_lp[l] = next();
                    st.stages_l[i].c_bp[l] = next();
                }
            }
        }
        for c in 0..SONA_V5_CELLS_PER_STRIP {
            for l in 0..4 {
                st.stages_d[c].vca_b_makeup[l] = next();
                st.stages_s[c].drive[l] = next();
                st.stages_s[c].g_even[l] = next();
                st.stages_s[c].wf_mix[l] = next();
                st.stages_s[c].lin_mix[l] = next();
            }
        }
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            st.w_ro_lr[0][f] = next();
        }
        if mask.is_stereo {
            for f in 0..SONA_V5_FEATURES_PER_STRIP {
                st.w_ro_lr[1][f] = next();
            }
        } else {
            st.w_ro_lr[1] = st.w_ro_lr[0];
        }
    }

    if mask.tier == Tier::Lite {
        model.g_di_lr[0] = next();
        model.g_di_lr[1] = if mask.is_stereo {
            next()
        } else {
            model.g_di_lr[0]
        };
    }

    if mask.opt_acoustic {
        for k in tier_new_t_dense_range(mask.tier) {
            model.t_dense_l[k] = next();
            model.t_dense_r[k] = if mask.is_stereo {
                next()
            } else {
                model.t_dense_l[k]
            };
        }
        for m in tier_new_l_modal_range(mask.tier) {
            let b = &mut model.l_modal[m];
            b.log2_fc_hz = next();
            b.k = next();
            b.w_lp_l = next();
            b.w_bp_l = next();
            if mask.is_stereo {
                b.w_lp_r = next();
                b.w_bp_r = next();
            } else {
                b.w_lp_r = b.w_lp_l;
                b.w_bp_r = b.w_bp_l;
            }
        }
        for r in tier_new_er_range(mask.tier) {
            if model.t_sparse_er[r].delay_samples_48k > 0.0 {
                model.t_sparse_er[r].gain_l = next();
                model.t_sparse_er[r].gain_r = if mask.is_stereo {
                    next()
                } else {
                    model.t_sparse_er[r].gain_l
                };
            }
        }
    }
}

/// Extracts active single-tier gradients in exact correspondence with [`pack_tier_params`].
#[must_use]
pub fn pack_tier_grads(
    model: &SonaV5ModelF64,
    grads: &SonaV5EvalGrads,
    mask: TierParamMask,
) -> Vec<f64> {
    let mut g = Vec::with_capacity(384);
    for s in tier_new_strip_range(mask.tier) {
        let sg = &grads.strips[s];
        for l in 0..4 {
            g.push(if mask.is_stereo {
                sg.w_in_mid[l]
            } else {
                sg.w_in_mid[l] + sg.w_in_side[l]
            });
        }
        if mask.is_stereo {
            for l in 0..4 {
                g.push(sg.w_in_side[l]);
            }
        }
        for i in 0..SONA_V5_STAGES_L {
            for l in 0..4 {
                g.push(sg.stages_l[i].log2_fc_hz[l]);
                g.push(sg.stages_l[i].k[l]);
            }
            if i < SONA_V5_CELLS_PER_STRIP {
                for l in 0..4 {
                    g.push(sg.stages_l[i].c_u[l]);
                    g.push(sg.stages_l[i].c_lp[l]);
                    g.push(sg.stages_l[i].c_bp[l]);
                }
            }
        }
        for c in 0..SONA_V5_CELLS_PER_STRIP {
            for l in 0..4 {
                g.push(sg.stages_d[c].vca_b_makeup[l]);
                g.push(sg.stages_s[c].drive[l]);
                g.push(sg.stages_s[c].g_even[l]);
                g.push(sg.stages_s[c].wf_mix[l]);
                g.push(sg.stages_s[c].lin_mix[l]);
            }
        }
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            g.push(if mask.is_stereo {
                sg.w_ro_lr[0][f]
            } else {
                sg.w_ro_lr[0][f] + sg.w_ro_lr[1][f]
            });
        }
        if mask.is_stereo {
            for f in 0..SONA_V5_FEATURES_PER_STRIP {
                g.push(sg.w_ro_lr[1][f]);
            }
        }
    }

    if mask.tier == Tier::Lite {
        g.push(if mask.is_stereo {
            grads.g_di_lr[0]
        } else {
            grads.g_di_lr[0] + grads.g_di_lr[1]
        });
        if mask.is_stereo {
            g.push(grads.g_di_lr[1]);
        }
    }

    if mask.opt_acoustic {
        for k in tier_new_t_dense_range(mask.tier) {
            g.push(if mask.is_stereo {
                grads.t_dense_l[k]
            } else {
                grads.t_dense_l[k] + grads.t_dense_r[k]
            });
            if mask.is_stereo {
                g.push(grads.t_dense_r[k]);
            }
        }
        for m in tier_new_l_modal_range(mask.tier) {
            let bg = &grads.l_modal[m];
            g.push(bg.log2_fc_hz);
            g.push(bg.k);
            g.push(if mask.is_stereo {
                bg.w_lp_l
            } else {
                bg.w_lp_l + bg.w_lp_r
            });
            g.push(if mask.is_stereo {
                bg.w_bp_l
            } else {
                bg.w_bp_l + bg.w_bp_r
            });
            if mask.is_stereo {
                g.push(bg.w_lp_r);
                g.push(bg.w_bp_r);
            }
        }
        for r in tier_new_er_range(mask.tier) {
            if model.t_sparse_er[r].delay_samples_48k > 0.0 {
                g.push(if mask.is_stereo {
                    grads.t_sparse_er[r].gain_l
                } else {
                    grads.t_sparse_er[r].gain_l + grads.t_sparse_er[r].gain_r
                });
                if mask.is_stereo {
                    g.push(grads.t_sparse_er[r].gain_r);
                }
            }
        }
    }

    g
}

/// Block-Diagonal Empirical-Fisher preconditioned `L-BFGS` optimizer (`m = 7` history pairs)
/// operating on `160..320` active parameters per tier with projected box constraints.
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
            // Blend BB curvature scale with damped empirical diagonal Fisher (`<= 6x` relative
            // boost so log2_fc_hz & drive accelerate without turning tiny grads into SignSGD).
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
        // Negate and enforce strict descent against grad.
        let mut dir: Vec<f64> = r.into_iter().map(|v| -v).collect();
        let gd: f64 = (0..d).map(|k| grad[k] * dir[k]).sum();
        if !gd.is_finite() || gd >= 0.0 {
            let g_inf = grad[..d].iter().fold(0.0_f64, |mx, &v| mx.max(v.abs()));
            let scale = if g_inf > 1.0e-12 { 0.15 / g_inf } else { 0.0 };
            for k in 0..d {
                dir[k] = -grad[k] * scale;
            }
        }
        // Cap max component step so line search stays well-behaved across log2_fc_hz & drive.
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
    use crate::solver::model::SparseErTapF64;

    use super::*;

    #[test]
    fn test_pack_unpack_grads_acoustic_mono_and_stereo_and_lbfgs_edge_paths() {
        let mut model = SonaV5ModelF64::new(48_000.0);
        model.t_sparse_er[0] = SparseErTapF64 {
            delay_samples_48k: 144.0,
            gain_l: 0.15,
            gain_r: -0.12,
            damp_log2_fc_hz: 11.5,
        };
        let mut grads = SonaV5EvalGrads {
            g_di_lr: [0.2, -0.1],
            ..SonaV5EvalGrads::default()
        };
        grads.t_dense_l[0] = 0.05;
        grads.t_dense_r[0] = -0.04;
        grads.l_modal[0].log2_fc_hz = 0.01;
        grads.l_modal[0].w_lp_l = 0.03;
        grads.l_modal[0].w_lp_r = 0.02;
        grads.t_sparse_er[0].gain_l = 0.07;
        grads.t_sparse_er[0].gain_r = -0.06;

        for is_stereo in [false, true] {
            let mask = TierParamMask {
                tier: Tier::Lite,
                is_stereo,
                opt_acoustic: true,
            };
            let (mut x, lo, hi) = pack_tier_params(&model, mask);
            let g = pack_tier_grads(&model, &grads, mask);
            assert_eq!(x.len(), g.len());
            for k in 0..x.len() {
                assert!(x[k] >= lo[k] && x[k] <= hi[k]);
                x[k] = (x[k] + 0.01).clamp(lo[k], hi[k]);
            }
            let mut m2 = model.clone();
            unpack_tier_params(&mut m2, mask, &x);
            let (x2, _, _) = pack_tier_params(&m2, mask);
            assert_eq!(x, x2);
        }

        // Exercise L-BFGS history ring eviction (> 7 pairs), step cap (> 0.75), and non-descent fallback.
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
        // Trigger non-descent fallback (`gd >= 0`) via negative curvature + reset_history.
        opt.s_hist.push(vec![1.0; 4]);
        opt.y_hist.push(vec![-10.0; 4]);
        opt.rho_hist.push(-1.0);
        let d_fb = opt.compute_direction(&[1.0, 1.0, 1.0, 1.0]);
        assert!(d_fb[0] < 0.0);
        opt.reset_history();
        assert!(opt.s_hist.is_empty());
    }
}
