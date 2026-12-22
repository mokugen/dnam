//! Double-precision (`f64`) mathematical forward + exact derivative primitives for `SONA v5.0`
//! strip atoms `L` (LTV `TPT-SVF`), `M` (`4x4` mixer + `ms_couple`), `D` (soft full-wave
//! ballistics + `UnifiedLogKneeVca`), and `S` (`AlgADAA1(4096)` + $C^2$ wavefolder; `ADR-0030`,
//! `ref[arch.operators.differentiability]`).

use dnam_kernels::{
    LOG_VCA_MAX_C_KNEE, LOG_VCA_MAX_ENV, LOG_VCA_MAX_OCT, LOG_VCA_MIN_C_KNEE, LOG_VCA_MIN_OCT,
    MAX_ALG_R, MAX_LTV_MOD_INPUT, MAX_LTV_TPT_G, MAX_LTV_TPT_K_EFF, MIN_TPT_G, SOFT_RECT_EPS,
};

/// Smooth quartic soft-rectifier on `[0, 2*eps]` matching `dnam_kernels::soft_rect_quartic_f32`
/// in `f64` (`phi(x <= 0) == 0.0`, `dphi(x <= 0) == 0.0`, `[STAB-ZERO-DC]`).
#[inline]
pub(in crate::solver::eval) fn soft_rect_quartic_f64(x: f64) -> (f64, f64) {
    let eps = f64::from(SOFT_RECT_EPS);
    let two_eps = 2.0 * eps;
    if x <= 0.0 || !x.is_finite() {
        return (0.0, 0.0);
    }
    if x >= two_eps {
        return (x - eps, 1.0);
    }
    let t = x / two_eps;
    let t2 = t * t;
    let phi = eps * (t2 * t) * (2.0 - t);
    let dphi = t2 * (3.0 - 2.0 * t);
    (phi, dphi)
}

/// Evaluated LTV `TPT-SVF` forward coefficients and clamp openness flags for one lane.
#[derive(Clone, Copy, Debug)]
pub(in crate::solver::eval) struct LtvCoeffsF64 {
    pub a1: f64,
    pub a2: f64,
    pub a3: f64,
    pub g: f64,
    pub k: f64,
    pub g_scale: f64,
    pub g_eff_raw: f64,
    pub e_c: f64,
    pub p_c: f64,
    pub e_pos: f64,
    pub oct_open: bool,
    pub g_open: bool,
    pub k_open: bool,
    pub e_pos_open: bool,
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(in crate::solver::eval) fn eval_ltv_coeffs_f64(
    g_base: f64,
    k_base: f64,
    w_g: f64,
    w_p: f64,
    w_k: f64,
    e_prev: f64,
    p_carrier: f64,
) -> LtvCoeffsF64 {
    let mod_lim = f64::from(MAX_LTV_MOD_INPUT);
    let e_c = e_prev.clamp(-mod_lim, mod_lim);
    let p_c = p_carrier.clamp(-mod_lim, mod_lim);
    let oct_raw = w_g * e_c + w_p * p_c;
    let oct_open = (-5.0..=5.0).contains(&oct_raw);
    let g_scale = 2.0_f64.powf(oct_raw.clamp(-5.0, 5.0));
    let g_eff_raw = g_base * g_scale;
    let min_g = f64::from(MIN_TPT_G);
    let max_g = f64::from(MAX_LTV_TPT_G);
    let g_open = (min_g..=max_g).contains(&g_eff_raw);
    let g = g_eff_raw.clamp(min_g, max_g);

    let e_pos_open = e_c > 0.0;
    let e_pos = if e_pos_open { e_c } else { 0.0 };
    let max_k = f64::from(MAX_LTV_TPT_K_EFF);
    let k_eff_raw = k_base + w_k * e_pos;
    let k_open = (0.0..=max_k).contains(&k_eff_raw);
    let k = k_eff_raw.clamp(0.0, max_k);

    let a1 = 1.0 / (1.0 + g * (g + k));
    let a2 = g * a1;
    let a3 = g * a2;
    LtvCoeffsF64 {
        a1,
        a2,
        a3,
        g,
        k,
        g_scale,
        g_eff_raw,
        e_c,
        p_c,
        e_pos,
        oct_open,
        g_open,
        k_open,
        e_pos_open,
    }
}

/// Forward gain and exact derivatives of `UnifiedLogKneeVca` in `f64`.
#[derive(Clone, Copy, Debug)]
pub(in crate::solver::eval) struct VcaDerivsF64 {
    pub g: f64,
    pub dg_de: f64,
    pub dg_dtheta: f64,
    pub dg_dcknee: f64,
    pub dg_dlscale: f64,
    pub dg_dslope: f64,
    pub dg_dbmakeup: f64,
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(in crate::solver::eval) fn eval_vca_f64(
    e: f64,
    theta_lin: f64,
    c_knee: f64,
    l_scale: f64,
    slope: f64,
    b_makeup: f64,
) -> VcaDerivsF64 {
    let max_env = f64::from(LOG_VCA_MAX_ENV);
    let min_ck = f64::from(LOG_VCA_MIN_C_KNEE);
    let max_ck = f64::from(LOG_VCA_MAX_C_KNEE);
    let min_oct = f64::from(LOG_VCA_MIN_OCT);
    let max_oct = f64::from(LOG_VCA_MAX_OCT);

    let th = theta_lin.clamp(0.0, max_env);
    let ck = c_knee.clamp(min_ck, max_ck);
    let ls = l_scale.clamp(-40.0, 40.0);
    let sl = slope.clamp(-32.0, 32.0);
    let bm = b_makeup.clamp(min_oct, max_oct);

    let e_open = e > 0.0 && e < max_env;
    let e_c = e.clamp(0.0, max_env);
    let excess_lin = e_c - th;
    let ex_open = excess_lin > 0.0;
    let e_excess = (if ex_open { excess_lin } else { 0.0 }) + ck;
    let log_v = e_excess.log2();
    let dlog_dx = 1.0 / (e_excess * core::f64::consts::LN_2);
    let oct_raw = log_v - ls;
    let oct_open = oct_raw > 0.0;
    let excess_oct = if oct_open { oct_raw } else { 0.0 };
    let exp_arg_raw = bm - sl * excess_oct;
    let arg_open = exp_arg_raw > min_oct && exp_arg_raw < max_oct;
    let g = 2.0_f64.powf(exp_arg_raw.clamp(min_oct, max_oct));
    if !arg_open {
        return VcaDerivsF64 {
            g,
            dg_de: 0.0,
            dg_dtheta: 0.0,
            dg_dcknee: 0.0,
            dg_dlscale: 0.0,
            dg_dslope: 0.0,
            dg_dbmakeup: 0.0,
        };
    }
    let dg_darg = g * core::f64::consts::LN_2;
    let dg_dbmakeup = dg_darg;
    let dg_dslope = -dg_darg * excess_oct;
    if !oct_open {
        return VcaDerivsF64 {
            g,
            dg_de: 0.0,
            dg_dtheta: 0.0,
            dg_dcknee: 0.0,
            dg_dlscale: 0.0,
            dg_dslope,
            dg_dbmakeup,
        };
    }
    let dg_doct = -dg_darg * sl;
    let dg_dlscale = -dg_doct;
    let dg_dexcess = dg_doct * dlog_dx;
    let dg_dcknee = dg_dexcess;
    let dg_de = if ex_open && e_open { dg_dexcess } else { 0.0 };
    let dg_dtheta = if ex_open { -dg_dexcess } else { 0.0 };
    VcaDerivsF64 {
        g,
        dg_de,
        dg_dtheta,
        dg_dcknee,
        dg_dlscale,
        dg_dslope,
        dg_dbmakeup,
    }
}

#[derive(Clone, Copy)]
struct Dual2 {
    v: f64,
    dp: f64,
    dn: f64,
}

impl Dual2 {
    #[inline]
    const fn c(v: f64) -> Self {
        Self {
            v,
            dp: 0.0,
            dn: 0.0,
        }
    }
    #[inline]
    fn add(self, o: Self) -> Self {
        Self {
            v: self.v + o.v,
            dp: self.dp + o.dp,
            dn: self.dn + o.dn,
        }
    }
    #[inline]
    fn mul(self, o: Self) -> Self {
        Self {
            v: self.v * o.v,
            dp: self.dp * o.v + self.v * o.dp,
            dn: self.dn * o.v + self.v * o.dn,
        }
    }
    #[inline]
    fn rcp(self) -> Self {
        let inv = 1.0 / self.v;
        let m = -inv * inv;
        Self {
            v: inv,
            dp: self.dp * m,
            dn: self.dn * m,
        }
    }
    #[inline]
    fn scale(self, s: f64) -> Self {
        Self {
            v: self.v * s,
            dp: self.dp * s,
            dn: self.dn * s,
        }
    }
}

/// Evaluates `AlgADAA1(0.5)` `(odd, even)` values without dual-number derivative overhead
/// (`0-ULP` bit-identical to [`eval_alg_adaa1_f64_val_and_derivs`]).
#[inline]
pub(in crate::solver::eval) fn eval_alg_adaa1_f64_val_only(r_prev: f64, r_curr: f64) -> (f64, f64) {
    let lim = f64::from(MAX_ALG_R);
    let rp_v = r_prev.clamp(-lim, lim);
    let rn_v = r_curr.clamp(-lim, lim);
    if rp_v.abs().max(rn_v.abs()) == 0.0 {
        return (0.0, 0.0);
    }
    let sp_v = (1.0 + rp_v * rp_v).sqrt();
    let sn_v = (1.0 + rn_v * rn_v).sqrt();
    let inv_sp = 1.0 / sp_v;
    let inv_sn = 1.0 / sn_v;
    let inv_sum = 1.0 / (sn_v + sp_v);
    let tn_v = (rn_v * rn_v) / (sn_v + 1.0);
    let tp_v = (rp_v * rp_v) / (sp_v + 1.0);

    let raw_odd = ((rn_v + rp_v) * inv_sum) * (1.0 + (inv_sn * inv_sp) * 0.5);
    let t_sum = tn_v + tp_v;
    let t_prod = tn_v * tp_v;
    let even_num = ((t_sum * 2.0 + t_sum * t_sum) + t_prod * (1.0 + t_sum)) + rn_v * rp_v;
    let raw_even = ((even_num * inv_sum) * inv_sn) * inv_sp;
    (raw_odd.clamp(-1.0, 1.0), raw_even.clamp(0.0, 1.0))
}

/// Evaluates `AlgADAA1(0.5)` `(odd, even)` and exact analytic `f64` partial derivatives
/// `(d_odd_drp, d_odd_drn, d_even_drp, d_even_drn)` matching `dnam_kernels::eval_alg_adaa1_f32`.
#[inline]
pub(in crate::solver::eval) fn eval_alg_adaa1_f64_val_and_derivs(
    r_prev: f64,
    r_curr: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let lim = f64::from(MAX_ALG_R);
    let rp_v = r_prev.clamp(-lim, lim);
    let rn_v = r_curr.clamp(-lim, lim);
    if rp_v.abs().max(rn_v.abs()) == 0.0 {
        return (0.0, 0.0, 0.75, 0.75, 0.0, 0.0);
    }
    let rp = Dual2 {
        v: rp_v,
        dp: if r_prev.abs() < lim { 1.0 } else { 0.0 },
        dn: 0.0,
    };
    let rn = Dual2 {
        v: rn_v,
        dp: 0.0,
        dn: if r_curr.abs() < lim { 1.0 } else { 0.0 },
    };
    let sp_v = (1.0 + rp_v * rp_v).sqrt();
    let sn_v = (1.0 + rn_v * rn_v).sqrt();
    let sp = Dual2 {
        v: sp_v,
        dp: (rp_v / sp_v) * rp.dp,
        dn: 0.0,
    };
    let sn = Dual2 {
        v: sn_v,
        dp: 0.0,
        dn: (rn_v / sn_v) * rn.dn,
    };
    let inv_sp = sp.rcp();
    let inv_sn = sn.rcp();
    let inv_sum = sn.add(sp).rcp();
    let tn = Dual2 {
        v: (rn_v * rn_v) / (sn_v + 1.0),
        dp: 0.0,
        dn: sn.dn,
    };
    let tp = Dual2 {
        v: (rp_v * rp_v) / (sp_v + 1.0),
        dp: sp.dp,
        dn: 0.0,
    };

    let raw_odd = rn
        .add(rp)
        .mul(inv_sum)
        .mul(Dual2::c(1.0).add(inv_sn.mul(inv_sp).scale(0.5)));

    let t_sum = tn.add(tp);
    let t_prod = tn.mul(tp);
    let even_num = t_sum
        .scale(2.0)
        .add(t_sum.mul(t_sum))
        .add(t_prod.mul(Dual2::c(1.0).add(t_sum)))
        .add(rn.mul(rp));
    let raw_even = even_num.mul(inv_sum).mul(inv_sn).mul(inv_sp);

    let odd_open = raw_odd.v.abs() < 1.0;
    let even_open = raw_even.v > 0.0 && raw_even.v < 1.0;
    (
        raw_odd.v.clamp(-1.0, 1.0),
        raw_even.v.clamp(0.0, 1.0),
        if odd_open { raw_odd.dp } else { 0.0 },
        if odd_open { raw_odd.dn } else { 0.0 },
        if even_open { raw_even.dp } else { 0.0 },
        if even_open { raw_even.dn } else { 0.0 },
    )
}

/// Evaluates odd $C^2$ wavefolder ADAA1 value without derivative overhead (`0-ULP` bit-identical
/// to [`eval_c2_wf_odd_f64_val_and_derivs`]).
#[inline]
pub(in crate::solver::eval) fn eval_c2_wf_odd_f64_val_only(r_prev: f64, r_curr: f64) -> f64 {
    let lim = f64::from(MAX_ALG_R);
    let rp = r_prev.clamp(-lim, lim);
    let rn = r_curr.clamp(-lim, lim);
    let max_abs = rp.abs().max(rn.abs());
    if max_abs == 0.0 {
        return 0.0;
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
    let om = 1.0 - (m2 + d2);
    let q = om * om + 4.0 * m2 * d2;
    let wf_int = m * om * q;
    if max_abs <= 1.0 {
        return wf_int;
    }
    let dist = upper - lower;
    if inside <= 0.0 || dist <= 1.0e-12 {
        return 0.0;
    }
    wf_int * (inside / dist)
}

/// Evaluates odd $C^2$ wavefolder ADAA1 and exact analytic `f64` derivatives `(val, d_rp, d_rn)`
/// matching `dnam_kernels::eval_c2_wf_odd_val_and_deriv_f32`.
#[inline]
pub(in crate::solver::eval) fn eval_c2_wf_odd_f64_val_and_derivs(
    r_prev: f64,
    r_curr: f64,
) -> (f64, f64, f64) {
    let lim = f64::from(MAX_ALG_R);
    let rp = r_prev.clamp(-lim, lim);
    let rn = r_curr.clamp(-lim, lim);
    let max_abs = rp.abs().max(rn.abs());
    if max_abs == 0.0 {
        return (0.0, 0.5, 0.5);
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
    let om = 1.0 - (m2 + d2);
    let q = om * om + 4.0 * m2 * d2;
    let wf_int = m * om * q;

    if max_abs <= 1.0 {
        let dq_dm = 4.0 * m * (2.0 * d2 - om);
        let dq_dd = 4.0 * d * (2.0 * m2 - om);
        let dwf_dm = (om - 2.0 * m2) * q + m * om * dq_dm;
        let dwf_dd = m * (-2.0 * d * q + om * dq_dd);
        let sign = if rn >= rp { 1.0 } else { -1.0 };
        let dwf_drn = 0.5 * (dwf_dm + sign * dwf_dd);
        let dwf_drp = 0.5 * (dwf_dm - sign * dwf_dd);
        return (wf_int, dwf_drp, dwf_drn);
    }
    let dist = upper - lower;
    if inside <= 0.0 || dist <= 1.0e-12 {
        return (0.0, 0.0, 0.0);
    }
    let wf_val = wf_int * (inside / dist);
    let w_pt = |r: f64| -> f64 {
        if r.abs() >= 1.0 {
            0.0
        } else {
            let t = 1.0 - r * r;
            r * t * t * t
        }
    };
    let diff = rn - rp;
    let d_rn = if r_curr.abs() < lim {
        (w_pt(rn) - wf_val) / diff
    } else {
        0.0
    };
    let d_rp = if r_prev.abs() < lim {
        (wf_val - w_pt(rp)) / diff
    } else {
        0.0
    };
    (wf_val, d_rp, d_rn)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_soft_rect_quartic_f64_zero_dc_and_kernel_parity() {
        for z in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY, -1.0, -0.0, 0.0] {
            assert_eq!(soft_rect_quartic_f64(z), (0.0, 0.0), "z={z:?}");
        }
        let eps = f64::from(SOFT_RECT_EPS);
        for &z in &[
            -0.01_f32, 0.0, 0.00025, 0.0005, 0.001, 0.0015, 0.002, 0.005, 0.25,
        ] {
            let (p64, dp64) = soft_rect_quartic_f64(f64::from(z));
            let (p32, dp32) = dnam_kernels::soft_rect_quartic_f32(z);
            assert!(
                (p64 - f64::from(p32)).abs() < 1.0e-7,
                "z={z} p64={p64} p32={p32}"
            );
            assert!(
                (dp64 - f64::from(dp32)).abs() < 1.0e-7,
                "z={z} dp64={dp64} dp32={dp32}"
            );
        }
        let (p_mid, dp_mid) = soft_rect_quartic_f64(eps);
        assert!((p_mid - 0.1875 * eps).abs() < 1.0e-15);
        assert!((dp_mid - 0.5).abs() < 1.0e-15);
    }

    #[test]
    fn test_alg_adaa1_and_c2_wf_odd_boundary_and_crossing_derivs() {
        // Exact zero degenerate cases
        let (o0, e0, dop0, don0, dep0, den0) = eval_alg_adaa1_f64_val_and_derivs(0.0, 0.0);
        assert_eq!(
            (o0, e0, dop0, don0, dep0, den0),
            (0.0, 0.0, 0.75, 0.75, 0.0, 0.0)
        );
        let (w0, dwp0, dwn0) = eval_c2_wf_odd_f64_val_and_derivs(0.0, 0.0);
        assert_eq!((w0, dwp0, dwn0), (0.0, 0.5, 0.5));

        // C2 wavefolder crossing |r| = 1.0 (matches central FD)
        let (rp, rn) = (-0.45_f64, 1.35_f64);
        let (v, drp, drn) = eval_c2_wf_odd_f64_val_and_derivs(rp, rn);
        assert!(v.is_finite());
        let eps = 1.0e-6;
        let fd_rp = (eval_c2_wf_odd_f64_val_and_derivs(rp + eps, rn).0
            - eval_c2_wf_odd_f64_val_and_derivs(rp - eps, rn).0)
            / (2.0 * eps);
        let fd_rn = (eval_c2_wf_odd_f64_val_and_derivs(rp, rn + eps).0
            - eval_c2_wf_odd_f64_val_and_derivs(rp, rn - eps).0)
            / (2.0 * eps);
        assert!((drp - fd_rp).abs() < 1.0e-7, "drp={drp} fd={fd_rp}");
        assert!((drn - fd_rn).abs() < 1.0e-7, "drn={drn} fd={fd_rn}");

        // Completely outside [-1, 1] and rail-clamped beyond MAX_ALG_R
        assert_eq!(eval_c2_wf_odd_f64_val_and_derivs(1.5, 2.5), (0.0, 0.0, 0.0));
        let lim = f64::from(MAX_ALG_R) + 10.0;
        let (_, drp_c, drn_c) = eval_c2_wf_odd_f64_val_and_derivs(-lim, lim);
        assert_eq!((drp_c, drn_c), (0.0, 0.0));
        let (_, _, dop_c, don_c, _, _) = eval_alg_adaa1_f64_val_and_derivs(-lim, lim);
        assert_eq!((dop_c, don_c), (0.0, 0.0));

        // 0-ULP bit-exactness between val-only and val-and-derivs paths.
        for &(a, b) in &[
            (0.0, 0.0),
            (-0.45, 1.35),
            (0.22, -0.78),
            (1.5, 2.5),
            (-lim, lim),
            (0.99, 0.99),
        ] {
            let (o_ref, e_ref, _, _, _, _) = eval_alg_adaa1_f64_val_and_derivs(a, b);
            let (o_val, e_val) = eval_alg_adaa1_f64_val_only(a, b);
            assert_eq!(o_val.to_bits(), o_ref.to_bits());
            assert_eq!(e_val.to_bits(), e_ref.to_bits());
            let (w_ref, _, _) = eval_c2_wf_odd_f64_val_and_derivs(a, b);
            let w_val = eval_c2_wf_odd_f64_val_only(a, b);
            assert_eq!(w_val.to_bits(), w_ref.to_bits());
        }
    }
}
