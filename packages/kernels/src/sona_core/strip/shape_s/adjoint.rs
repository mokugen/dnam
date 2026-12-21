//! Scalar reverse-mode pullback for `SONA v5.0` Atom `S` (demagnetized `Play-ADAA1` hysteresis,
//! clamped `AlgADAA1(4096, NR3)`, $C^2$ cubed-envelope wavefolder, zero-DC `g_even`, and
//! delay-matched linear residual `lin_mix`; `ADR-0030`, `ref[arch.operators.differentiability]`,
//! `ref[dsp.op-n.hysteresis.quadrature]`).
//!
//! Strictly `#![no_std]`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`, and
//! `spirv-unknown-naga-wgsl`-clean.

use crate::simd::{
    MAX_PARALRU_R_F32, canonicalize_zero_f32_bits, const_abs_f32, scalar_rcp_pos_nr3_f32,
};
use crate::sona_core::poly_adaa::{
    MAX_ALG_R, TINY_CROSSING_EPS, eval_alg_adaa1_backward_f32, eval_alg_adaa1_f32,
    scrub_clamped_alg_endpoint_f32,
};

use super::{
    MAX_SHAPE_S_DRIVE, MAX_SHAPE_S_G_EVEN, MAX_SHAPE_S_HYST_ETA, MAX_SHAPE_S_HYST_RHO,
    SHAPE_S_SAFETY_RAIL,
};

/// Scalar Atom `S` step parameters for reverse-mode differentiation.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ShapeSScalarParams {
    pub drive: f32,
    pub g_even: f32,
    pub wf_mix: f32,
    pub lin_mix: f32,
    pub hyst_rho: f32,
    pub hyst_eta: f32,
    pub alpha_demag: f32,
}

/// Scalar Atom `S` forward inputs and previous-step states for reverse-mode pullback.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ShapeSStepIn {
    pub r_prev: f32,
    pub play_prev: f32,
    pub d_prev: f32,
    pub d_curr: f32,
}

/// Scalar Atom `S` upstream adjoint sensitivities feeding [`eval_shape_s_step_adjoint`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ShapeSOutAdjoint {
    pub adj_y: f32,
    pub adj_r_curr: f32,
    pub adj_play_curr: f32,
}

/// Scalar Atom `S` reverse-mode pullback for one `1x`/`2x` subsample step (`Box2` off).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ShapeSStepAdjoint {
    pub adj_r_prev: f32,
    pub adj_play_prev: f32,
    pub adj_d_prev: f32,
    pub adj_d_curr: f32,
    pub adj_drive: f32,
    pub adj_g_even: f32,
    pub adj_wf_mix: f32,
    pub adj_lin_mix: f32,
    pub adj_hyst_rho: f32,
    pub adj_hyst_eta: f32,
}

/// Evaluates scalar $C^2$ wavefolder odd ADAA1 `(wf_odd, dwf_dr_prev, dwf_dr_curr)` with zero `FDIV`
/// and exact cancellation-free interior differentiation.
#[inline]
#[must_use]
pub fn eval_c2_wf_odd_val_and_deriv_f32(r_prev: f32, r_curr: f32) -> (f32, f32, f32) {
    let rp = scrub_clamped_alg_endpoint_f32(r_prev);
    let rn = scrub_clamped_alg_endpoint_f32(r_curr);
    let max_abs = const_abs_f32(rp).max(const_abs_f32(rn));
    if max_abs <= 0.0 {
        return (0.0, 0.0, 0.0);
    }

    let lower = rp.min(rn);
    let upper = rp.max(rn);
    let cl_lo = lower.clamp(-1.0, 1.0);
    let cl_hi = upper.clamp(-1.0, 1.0);
    let inside = (cl_hi - cl_lo).max(0.0);
    let m = 0.5 * (cl_hi + cl_lo);
    let d = 0.5 * (cl_hi - cl_lo);
    let m2 = m * m;
    let d2 = d * d;
    let s = m2 + d2;
    let om = 1.0 - s;
    let q = om * om + 4.0 * m2 * d2;
    let wf_int = m * om * q;

    if max_abs <= 1.0 {
        // Cancellation-free polynomial derivatives on interior [-1, 1]^2.
        let dq_dm = 4.0 * m * (2.0 * d2 - om);
        let dq_dd = 4.0 * d * (2.0 * m2 - om);
        let dwf_dm = (om - 2.0 * m2) * q + m * om * dq_dm;
        let dwf_dd = m * (-2.0 * d * q + om * dq_dd);
        let sign = if rn >= rp { 1.0 } else { -1.0 };
        let dwf_drn = 0.5 * (dwf_dm + sign * dwf_dd);
        let dwf_drp = 0.5 * (dwf_dm - sign * dwf_dd);
        return (canonicalize_zero_f32_bits(wf_int), dwf_drp, dwf_drn);
    }

    // Rail-crossing or outside [-1, 1]: exact F_odd(r) = -(1/8)(1 - r^2)^4 on [-1, 1], 0 outside.
    let dist = upper - lower;
    if inside <= 0.0 || dist <= TINY_CROSSING_EPS {
        return (0.0, 0.0, 0.0);
    }
    let inv_dist = scalar_rcp_pos_nr3_f32(dist);
    let wf_val = wf_int * (inside * inv_dist);
    let w_odd_pt = |r: f32| -> f32 {
        if const_abs_f32(r) >= 1.0 {
            0.0
        } else {
            let t = 1.0 - r * r;
            r * t * t * t
        }
    };
    let diff = rn - rp;
    let inv_signed = if diff >= 0.0 { inv_dist } else { -inv_dist };
    let dwf_drn = (w_odd_pt(rn) - wf_val) * inv_signed;
    let dwf_drp = (wf_val - w_odd_pt(rp)) * inv_signed;
    (canonicalize_zero_f32_bits(wf_val), dwf_drp, dwf_drn)
}

/// Exact reverse-mode pullback for one scalar `1x`/`2x` Atom `S` step with demagnetized
/// `Play-ADAA1` hysteresis (`ref[arch.operators.differentiability]`,
/// `ref[dsp.op-n.hysteresis.quadrature]`).
#[inline]
#[must_use]
pub fn eval_shape_s_step_adjoint(
    step_in: &ShapeSStepIn,
    params: &ShapeSScalarParams,
    out_adj: &ShapeSOutAdjoint,
) -> ShapeSStepAdjoint {
    let drive = params.drive.clamp(0.0, MAX_SHAPE_S_DRIVE);
    let g_even = params.g_even.clamp(-MAX_SHAPE_S_G_EVEN, MAX_SHAPE_S_G_EVEN);
    let wf_mix = params.wf_mix.clamp(0.0, 1.0);
    let lin_mix = params.lin_mix.clamp(0.0, 1.0);
    let hyst_rho = params.hyst_rho.clamp(0.0, MAX_SHAPE_S_HYST_RHO);
    let hyst_eta = params.hyst_eta.clamp(0.0, MAX_SHAPE_S_HYST_ETA);
    let alpha_demag = params.alpha_demag.clamp(0.0, MAX_PARALRU_R_F32);

    let d_c =
        canonicalize_zero_f32_bits(step_in.d_curr).clamp(-SHAPE_S_SAFETY_RAIL, SHAPE_S_SAFETY_RAIL);
    let d_p =
        canonicalize_zero_f32_bits(step_in.d_prev).clamp(-SHAPE_S_SAFETY_RAIL, SHAPE_S_SAFETY_RAIL);
    let d_aligned = 0.5 * (d_c + d_p);
    let r_raw = d_c * drive;
    let r_open = const_abs_f32(r_raw) < MAX_ALG_R;
    let r_safe = scrub_clamped_alg_endpoint_f32(r_raw);
    let r_p = scrub_clamped_alg_endpoint_f32(step_in.r_prev);
    let play_p = scrub_clamped_alg_endpoint_f32(step_in.play_prev);

    let p_dec = alpha_demag * play_p;
    let diff = r_safe - p_dec;
    let (p_new, dp_dr, dp_dp_prev, dp_drho) = if hyst_rho <= 0.0 {
        (r_safe, 1.0_f32, 0.0_f32, 0.0_f32)
    } else if diff > hyst_rho {
        (
            canonicalize_zero_f32_bits(r_safe - hyst_rho),
            1.0_f32,
            0.0_f32,
            -1.0_f32,
        )
    } else if diff < -hyst_rho {
        (
            canonicalize_zero_f32_bits(r_safe + hyst_rho),
            1.0_f32,
            0.0_f32,
            1.0_f32,
        )
    } else {
        (canonicalize_zero_f32_bits(p_dec), 0.0_f32, alpha_demag, 0.0)
    };
    let r_eff = if hyst_rho > 0.0 && hyst_eta > 0.0 {
        scrub_clamped_alg_endpoint_f32(r_safe + hyst_eta * (p_new - r_safe))
    } else {
        r_safe
    };

    let (alg_odd, alg_even, _) = eval_alg_adaa1_f32(r_p, r_eff);
    let alg_bwd = eval_alg_adaa1_backward_f32(r_p, r_eff);
    let (wf_odd, dwf_drp, dwf_drn) = if wf_mix > 0.0 {
        eval_c2_wf_odd_val_and_deriv_f32(r_p, r_eff)
    } else {
        (0.0, 0.0, 0.0)
    };

    let odd_wf = (1.0 - wf_mix) * alg_odd + wf_mix * wf_odd;
    let nonlin = odd_wf + g_even * alg_even;
    let one_m_lin = 1.0 - lin_mix;

    let adj_y = out_adj.adj_y;
    let adj_nonlin = adj_y * one_m_lin;
    let adj_d_aligned = adj_y * lin_mix;
    let adj_lin_mix = adj_y * (d_aligned - nonlin);
    let adj_g_even = adj_nonlin * alg_even;
    let adj_odd_wf = adj_nonlin;
    let adj_wf_mix = if wf_mix > 0.0 {
        adj_odd_wf * (wf_odd - alg_odd)
    } else {
        let (wf0, _, _) = eval_c2_wf_odd_val_and_deriv_f32(r_p, r_eff);
        adj_odd_wf * (wf0 - alg_odd)
    };

    let adj_alg_odd = adj_odd_wf * (1.0 - wf_mix);
    let adj_wf_odd = adj_odd_wf * wf_mix;
    let adj_alg_even = adj_nonlin * g_even;

    let adj_r_prev = adj_alg_odd * alg_bwd.d_odd_dr_prev
        + adj_alg_even * alg_bwd.d_even_dr_prev
        + adj_wf_odd * dwf_drp;
    let adj_r_eff = out_adj.adj_r_curr
        + adj_alg_odd * alg_bwd.d_odd_dr_curr
        + adj_alg_even * alg_bwd.d_even_dr_curr
        + adj_wf_odd * dwf_drn;

    let adj_hyst_eta = adj_r_eff * (p_new - r_safe);
    let adj_p_tot = out_adj.adj_play_curr + adj_r_eff * hyst_eta;
    let adj_r_safe = adj_r_eff * (1.0 - hyst_eta) + adj_p_tot * dp_dr;
    let adj_play_prev = adj_p_tot * dp_dp_prev;
    let adj_hyst_rho = adj_p_tot * dp_drho;

    let adj_r_raw = if r_open { adj_r_safe } else { 0.0 };
    let adj_d_curr = 0.5 * adj_d_aligned + adj_r_raw * drive;
    let adj_d_prev = 0.5 * adj_d_aligned;
    let adj_drive = adj_r_raw * d_c;

    ShapeSStepAdjoint {
        adj_r_prev,
        adj_play_prev,
        adj_d_prev,
        adj_d_curr,
        adj_drive,
        adj_g_even,
        adj_wf_mix,
        adj_lin_mix,
        adj_hyst_rho,
        adj_hyst_eta,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn alg_adaa1_f64(rp: f64, rn: f64) -> (f64, f64) {
        let sp = (1.0 + rp * rp).sqrt();
        let sn = (1.0 + rn * rn).sqrt();
        let odd = (rn + rp) / (sn + sp) * (1.0 + 0.5 / (sn * sp));
        let tp = rp * rp / (sp + 1.0);
        let tn = rn * rn / (sn + 1.0);
        let ts = tp + tn;
        let even = (2.0 * ts + ts * ts + tp * tn * (1.0 + ts) + rn * rp) / ((sn + sp) * sn * sp);
        (odd, even)
    }

    fn wf_odd_adaa1_f64(rp: f64, rn: f64) -> f64 {
        let f_anti = |r: f64| -> f64 {
            if r.abs() >= 1.0 {
                0.0
            } else {
                -0.125 * (1.0 - r * r).powi(4)
            }
        };
        if (rn - rp).abs() < 1.0e-12 {
            let m = 0.5 * (rp + rn);
            if m.abs() >= 1.0 {
                0.0
            } else {
                m * (1.0 - m * m).powi(3)
            }
        } else {
            (f_anti(rn) - f_anti(rp)) / (rn - rp)
        }
    }

    #[derive(Copy, Clone)]
    struct ShapeSLossF64 {
        rp: f64,
        play_p: f64,
        dp: f64,
        dc: f64,
        drive: f64,
        g_even: f64,
        wf_mix: f64,
        lin_mix: f64,
        hyst_rho: f64,
        hyst_eta: f64,
        alpha_demag: f64,
        w_y: f64,
        w_r: f64,
        w_p: f64,
    }

    impl ShapeSLossF64 {
        fn eval(&self) -> f64 {
            let r = self.dc * self.drive;
            let p_dec = self.alpha_demag * self.play_p;
            let p_new = if self.hyst_rho <= 0.0 {
                r
            } else {
                r - (r - p_dec).clamp(-self.hyst_rho, self.hyst_rho)
            };
            let r_eff = r + self.hyst_eta * (p_new - r);
            let (ao, ae) = alg_adaa1_f64(self.rp, r_eff);
            let wo = wf_odd_adaa1_f64(self.rp, r_eff);
            let odd_wf = (1.0 - self.wf_mix) * ao + self.wf_mix * wo;
            let nonlin = odd_wf + self.g_even * ae;
            let y = (1.0 - self.lin_mix) * nonlin + self.lin_mix * 0.5 * (self.dc + self.dp);
            self.w_y * y + self.w_r * r_eff + self.w_p * p_new
        }
    }

    /// verify[arch.operators.differentiability]
    /// verify[dsp.op-n.hysteresis.quadrature]
    #[test]
    fn test_shape_s_play_adaa1_adjoint_fd_under_1e6_all_regimes() {
        // Cover: (1) bypass rho=eta=0, (2) active sliding-up diff > rho,
        // (3) active sliding-down diff < -rho, (4) active stuck |diff| < rho, (5) wf_mix == 0.
        let cases = [
            (
                0.25_f32, 0.1_f32, -0.15_f32, 0.32_f32, 1.8_f32, 0.4_f32, 0.35_f32, 0.3_f32,
                0.0_f32, 0.0_f32, 0.99_f32,
            ),
            (
                -0.4, 0.12, 0.25, 0.65, 2.2, -0.35, 0.45, 0.2, 0.35, 0.60, 0.985,
            ),
            (
                0.35, 0.55, -0.2, -0.72, 2.4, 0.28, 0.3, 0.25, 0.40, 0.55, 0.99,
            ),
            (
                -0.2, 0.48, 0.18, 0.22, 1.9, -0.22, 0.0, 0.35, 0.50, 0.70, 0.98,
            ),
        ];
        let eps = 1.0e-6_f64;
        for (rp, pp, dp, dc, drive, ge, wf, lm, rho, eta, adem) in cases {
            let sp = ShapeSScalarParams {
                drive,
                g_even: ge,
                wf_mix: wf,
                lin_mix: lm,
                hyst_rho: rho,
                hyst_eta: eta,
                alpha_demag: adem,
            };
            let step_in = ShapeSStepIn {
                r_prev: rp,
                play_prev: pp,
                d_prev: dp,
                d_curr: dc,
            };
            let out_adj = ShapeSOutAdjoint {
                adj_y: 1.0,
                adj_r_curr: 0.25,
                adj_play_curr: if rho > 0.0 { -0.35 } else { 0.0 },
            };
            let g = eval_shape_s_step_adjoint(&step_in, &sp, &out_adj);
            let base = ShapeSLossF64 {
                rp: f64::from(rp),
                play_p: f64::from(pp),
                dp: f64::from(dp),
                dc: f64::from(dc),
                drive: f64::from(drive),
                g_even: f64::from(ge),
                wf_mix: f64::from(wf),
                lin_mix: f64::from(lm),
                hyst_rho: f64::from(rho),
                hyst_eta: f64::from(eta),
                alpha_demag: f64::from(adem),
                w_y: f64::from(out_adj.adj_y),
                w_r: f64::from(out_adj.adj_r_curr),
                w_p: f64::from(out_adj.adj_play_curr),
            };

            let check = |name: &str,
                         analytic: f32,
                         mut hi: ShapeSLossF64,
                         mut lo: ShapeSLossF64| {
                let _ = (&mut hi, &mut lo);
                let fd = (hi.eval() - lo.eval()) / (2.0 * eps);
                let rel = (f64::from(analytic) - fd).abs() / fd.abs().max(1.0);
                assert!(
                    rel < 1.0e-6,
                    "ShapeS FD mismatch {name} (rho={rho}, eta={eta}): analytic={analytic}, fd={fd}, rel={rel}"
                );
            };

            macro_rules_free_check(&base, eps, g, check);
        }
    }

    fn macro_rules_free_check(
        base: &ShapeSLossF64,
        eps: f64,
        g: ShapeSStepAdjoint,
        check: impl Fn(&str, f32, ShapeSLossF64, ShapeSLossF64),
    ) {
        let mut hi = *base;
        let mut lo = *base;
        hi.rp += eps;
        lo.rp -= eps;
        check("r_prev", g.adj_r_prev, hi, lo);

        let mut hi = *base;
        let mut lo = *base;
        hi.play_p += eps;
        lo.play_p -= eps;
        check("play_prev", g.adj_play_prev, hi, lo);

        let mut hi = *base;
        let mut lo = *base;
        hi.dp += eps;
        lo.dp -= eps;
        check("d_prev", g.adj_d_prev, hi, lo);

        let mut hi = *base;
        let mut lo = *base;
        hi.dc += eps;
        lo.dc -= eps;
        check("d_curr", g.adj_d_curr, hi, lo);

        let mut hi = *base;
        let mut lo = *base;
        hi.drive += eps;
        lo.drive -= eps;
        check("drive", g.adj_drive, hi, lo);

        let mut hi = *base;
        let mut lo = *base;
        hi.g_even += eps;
        lo.g_even -= eps;
        check("g_even", g.adj_g_even, hi, lo);

        let mut hi = *base;
        let mut lo = *base;
        hi.wf_mix += eps;
        lo.wf_mix -= eps;
        check("wf_mix", g.adj_wf_mix, hi, lo);

        let mut hi = *base;
        let mut lo = *base;
        hi.lin_mix += eps;
        lo.lin_mix -= eps;
        check("lin_mix", g.adj_lin_mix, hi, lo);

        if base.hyst_rho > 0.0 {
            let mut hi = *base;
            let mut lo = *base;
            hi.hyst_rho += eps;
            lo.hyst_rho -= eps;
            check("hyst_rho", g.adj_hyst_rho, hi, lo);

            let mut hi = *base;
            let mut lo = *base;
            hi.hyst_eta += eps;
            lo.hyst_eta -= eps;
            check("hyst_eta", g.adj_hyst_eta, hi, lo);
        }
    }
}
