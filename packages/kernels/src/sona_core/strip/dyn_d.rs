//! `SONA v5.0` Atom `D`: `StereoVec8` (`4L + 4R`) and `KernelVec4` (`4`-lane mono) 1-pole signed
//! leaky flux + rectified ballistics with vertical `vec4_L <-> vec4_R` `stereo_link in [0, 1]`
//! (`0` horizontal lane shuffles, `0.000 dB` L/R gain mismatch, `0 ULP` L->R crosstalk),
//! bidirectional `0-FDIV` `UnifiedLogKneeVca`, pooled `P -> D` AM/ring-mod `(1 + w_p * p_carrier)`,
//! and zero-at-silence dynamic bias `b_dyn * e[m]` (`ADR-0030`,
//! `ref[dsp.op-n.core.matryoshka-blocks]`, `ref[dsp.router.stereo-link-detector]`).
//!
//! Strictly `#![no_std]`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`, and
//! `spirv-unknown-naga-wgsl`-clean.

use crate::simd::{
    KernelVec4, LOG_VCA_MAX_C_KNEE, LOG_VCA_MAX_ENV, LOG_VCA_MAX_OCT, LOG_VCA_MIN_C_KNEE,
    LOG_VCA_MIN_OCT, MAX_PARALRU_R_F32, StereoVec8, UnifiedLogKneeVcaParams, fast_log2_vec4,
};
use crate::sona_core::paralru::soft_rect_quartic_vec4;

/// Maximum clamped magnitude for signed/rectified Atom `D` drive weights (`4.0`).
pub const MAX_DYN_D_BETA: f32 = 4.0;

/// Maximum clamped magnitude for `P -> D` AM/ring-mod carrier depth `w_p` (`4.0`).
pub const MAX_DYN_D_W_P: f32 = 4.0;

/// Maximum clamped magnitude for `P -> D` carrier input `p_carrier` (`64.0`).
pub const MAX_DYN_D_CARRIER: f32 = 64.0;

/// Maximum clamped magnitude for zero-at-silence dynamic bias `b_dyn` (`16.0`).
pub const MAX_DYN_D_B_DYN: f32 = 16.0;

/// Safety rail ceiling (`±1e9`, `REQ-7.2`).
pub const DYN_D_SAFETY_RAIL: f32 = 1.0e9;

const _: () = assert!(MAX_DYN_D_BETA == 4.0 && MAX_DYN_D_W_P == 4.0);
const _: () = assert!(MAX_DYN_D_B_DYN == 16.0 && DYN_D_SAFETY_RAIL == 1.0e9);

#[inline(always)]
fn clamp_vec4_safe<V: KernelVec4>(x: V, lo: f32, hi: f32, fallback: f32) -> V {
    V::select_le(x.abs(), V::splat(f32::MAX), x, V::splat(fallback))
        .clamp(V::splat(lo), V::splat(hi))
        .add(V::zero())
}

/// Per-lane `4`-vector parameterization of the bidirectional `0-FDIV` `UnifiedLogKneeVca`
/// (`slope > 0` compress, `slope < 0` downward expand/gate, `slope == 0 && b_makeup == 0` -> `1.0`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct UnifiedLogKneeVcaParamsVec4<V: KernelVec4> {
    pub theta_lin: V,
    pub c_knee: V,
    pub l_scale: V,
    pub slope: V,
    pub b_makeup: V,
}

impl<V: KernelVec4> UnifiedLogKneeVcaParamsVec4<V> {
    /// Returns bit-exact `1.0` (`0x3F80_0000`) idle pass-through per-lane VCA parameters.
    #[inline(always)]
    #[must_use]
    pub fn idle() -> Self {
        Self {
            theta_lin: V::zero(),
            c_knee: V::splat(1.0),
            l_scale: V::zero(),
            slope: V::zero(),
            b_makeup: V::zero(),
        }
    }

    /// Broadcasts scalar [`UnifiedLogKneeVcaParams`] across all 4 lanes.
    #[inline(always)]
    #[must_use]
    pub fn from_scalar(p: &UnifiedLogKneeVcaParams) -> Self {
        let c = p.clamped();
        Self {
            theta_lin: V::splat(c.theta_lin),
            c_knee: V::splat(c.c_knee),
            l_scale: V::splat(c.l_scale),
            slope: V::splat(c.slope),
            b_makeup: V::splat(c.b_makeup),
        }
    }

    /// Clamps every lane into its finite safe operational domain (`0 FDIV`).
    #[inline(always)]
    #[must_use]
    pub fn clamped(self) -> Self {
        Self {
            theta_lin: clamp_vec4_safe(self.theta_lin, 0.0, LOG_VCA_MAX_ENV, 0.0),
            c_knee: clamp_vec4_safe(self.c_knee, LOG_VCA_MIN_C_KNEE, LOG_VCA_MAX_C_KNEE, 1.0),
            l_scale: clamp_vec4_safe(self.l_scale, -40.0, 40.0, 0.0),
            slope: clamp_vec4_safe(self.slope, -32.0, 32.0, 0.0),
            b_makeup: clamp_vec4_safe(self.b_makeup, LOG_VCA_MIN_OCT, LOG_VCA_MAX_OCT, 0.0),
        }
    }
}

/// Evaluates per-lane bidirectional `0-FDIV` `UnifiedLogKneeVca` assuming `p` is already
/// [`UnifiedLogKneeVcaParamsVec4::clamped`] (`0-ULP` identical to
/// [`eval_unified_log_knee_vca_lanes_vec4`]).
#[inline(always)]
#[must_use]
pub(crate) fn eval_unified_log_knee_vca_lanes_preclamped_vec4<V: KernelVec4>(
    e: V,
    p: &UnifiedLogKneeVcaParamsVec4<V>,
) -> V {
    let zero = V::zero();
    let e_clean = e.max(zero).min(V::splat(LOG_VCA_MAX_ENV));
    let e_excess = e_clean.sub(p.theta_lin).max(zero).add(p.c_knee);
    let excess_oct = fast_log2_vec4(e_excess).sub(p.l_scale).max(zero);
    let exp_arg = p
        .b_makeup
        .fms(p.slope, excess_oct)
        .clamp(V::splat(LOG_VCA_MIN_OCT), V::splat(LOG_VCA_MAX_OCT));
    exp_arg.exp2_from_clamped()
}

/// Evaluates per-lane bidirectional `0-FDIV` `UnifiedLogKneeVca` across 4 SIMD lanes
/// (`0-ULP` parity with [`crate::simd::eval_unified_log_knee_vca_vec4`] when splatted).
#[inline(always)]
#[must_use]
pub fn eval_unified_log_knee_vca_lanes_vec4<V: KernelVec4>(
    e: V,
    params: &UnifiedLogKneeVcaParamsVec4<V>,
) -> V {
    let p = params.clamped();
    eval_unified_log_knee_vca_lanes_preclamped_vec4(e, &p)
}

/// Evaluates per-lane bidirectional `0-FDIV` `UnifiedLogKneeVca` across an 8-lane `StereoVec8`.
#[inline(always)]
#[must_use]
pub fn eval_unified_log_knee_vca_lanes_stereo8<S: StereoVec8>(
    e: S,
    params: &UnifiedLogKneeVcaParamsVec4<S::Half>,
) -> S {
    let (e_l, e_r) = e.into_lr();
    S::from_lr(
        eval_unified_log_knee_vca_lanes_vec4(e_l, params),
        eval_unified_log_knee_vca_lanes_vec4(e_r, params),
    )
}

/// Four-lane parameters for `SONA v5.0` Atom `D` (`ref[dsp.op-n.core.matryoshka-blocks]`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DynDParams4<V: KernelVec4> {
    /// 1-pole release decay pole `alpha_rel in [0.0, MAX_PARALRU_R_F32]`.
    pub alpha: V,
    /// Branchless $C^2$ asymmetric attack delta `delta_alpha = alpha_rel - alpha_atk in [0.0, alpha]`.
    pub delta_alpha: V,
    /// Signed leaky flux drive weight `beta_signed in [-4.0, 4.0]`.
    pub beta_signed: V,
    /// Full-wave $C^2$-rectified envelope drive weight `beta_rect in [0.0, 4.0]`.
    pub beta_rect: V,
    /// Vertical `vec4_L <-> vec4_R` stereo link weight in `[0.0, 1.0]` (`0` lane shuffles).
    pub stereo_link: V,
    /// Bidirectional `0-FDIV` Log-Knee VCA parameters (`slope > 0` compress, `slope < 0` gate).
    pub vca: UnifiedLogKneeVcaParamsVec4<V>,
    /// Pooled `P -> D` carrier AM/ring-mod depth `w_p in [-4.0, 4.0]`.
    pub w_p: V,
    /// Zero-at-silence dynamic bias sensitivity `b_dyn in [-16.0, 16.0]`.
    pub b_dyn: V,
}

impl<V: KernelVec4> DynDParams4<V> {
    /// Returns exact `0-ULP` continuous identity parameters (`D = I`, `e = 0`, `g_vca = 1.0`).
    #[inline(always)]
    #[must_use]
    pub fn identity() -> Self {
        Self {
            alpha: V::zero(),
            delta_alpha: V::zero(),
            beta_signed: V::zero(),
            beta_rect: V::zero(),
            stereo_link: V::zero(),
            vca: UnifiedLogKneeVcaParamsVec4::idle(),
            w_p: V::zero(),
            b_dyn: V::zero(),
        }
    }

    /// Clamps every field into its unconditionally contractive, finite-safe domain.
    #[inline(always)]
    #[must_use]
    pub fn clamped(self) -> Self {
        let alpha = clamp_vec4_safe(self.alpha, 0.0, MAX_PARALRU_R_F32, 0.0);
        let delta_alpha = clamp_vec4_safe(self.delta_alpha, 0.0, MAX_PARALRU_R_F32, 0.0).min(alpha);
        Self {
            alpha,
            delta_alpha,
            beta_signed: clamp_vec4_safe(self.beta_signed, -MAX_DYN_D_BETA, MAX_DYN_D_BETA, 0.0),
            beta_rect: clamp_vec4_safe(self.beta_rect, 0.0, MAX_DYN_D_BETA, 0.0),
            stereo_link: clamp_vec4_safe(self.stereo_link, 0.0, 1.0, 0.0),
            vca: self.vca.clamped(),
            w_p: clamp_vec4_safe(self.w_p, -MAX_DYN_D_W_P, MAX_DYN_D_W_P, 0.0),
            b_dyn: clamp_vec4_safe(self.b_dyn, -MAX_DYN_D_B_DYN, MAX_DYN_D_B_DYN, 0.0),
        }
    }
}

/// Evaluates even-symmetric $C^2$ full-wave soft rectification `soft_rect(|u|)` (`0-ULP`
/// identical to `soft_rect(u) + soft_rect(-u)` because `soft_rect(z) == +0.0` for all `z <= 0`,
/// `0-ULP` `+0.0` at `u == ±0.0`, `0-ULP` Mechanism A2 even symmetry, zero `FDIV`/`FSQRT`).
#[inline(always)]
#[must_use]
pub fn smooth_full_wave_rect_vec4<V: KernelVec4>(u: V) -> V {
    let (rect, _) = soft_rect_quartic_vec4(u.abs());
    rect.flush_recursive_state()
}

/// Steps 4 mono `KernelVec4` Atom `D` lanes, updating `e_state` and returning `(d_out, e_new)`
/// (`0-ULP` bit-identical to [`step_dyn_d_stereo8`] when `u_L == u_R` and `p_L == p_R`;
/// `ref[dsp.op-n.core.matryoshka-blocks]`).
#[inline(always)]
pub fn step_dyn_d_vec4<V: KernelVec4>(
    u: V,
    p_carrier: V,
    e_state: &mut V,
    params: &DynDParams4<V>,
) -> (V, V) {
    let p = params.clamped();
    let one = V::splat(1.0);
    let rail = V::splat(DYN_D_SAFETY_RAIL);
    let neg_rail = V::splat(-DYN_D_SAFETY_RAIL);

    let u_c = u.flush_recursive_state().clamp(neg_rail, rail);
    let p_c = p_carrier
        .flush_recursive_state()
        .clamp(V::splat(-MAX_DYN_D_CARRIER), V::splat(MAX_DYN_D_CARRIER));

    let r_rect = smooth_full_wave_rect_vec4(u_c);
    let drive = p.beta_signed.mul(u_c).fma(p.beta_rect, r_rect);
    let one_m_alpha = one.sub(p.alpha);
    let e_prev = e_state.flush_recursive_state();
    let e_lin = p.alpha.mul(e_prev).fma(one_m_alpha, drive);
    let (phi_atk, _) = soft_rect_quartic_vec4(drive.sub(e_prev));
    let e_new = e_lin
        .fma(p.delta_alpha, phi_atk)
        .clamp(neg_rail, rail)
        .flush_recursive_state();
    *e_state = e_new;

    let g_vca = eval_unified_log_knee_vca_lanes_vec4(e_new, &p.vca);
    let am = one.fma(p.w_p, p_c);
    let d_out = g_vca
        .mul(am)
        .mul(u_c)
        .fma(p.b_dyn, e_new)
        .clamp(neg_rail, rail)
        .flush_recursive_state();
    (d_out, e_new)
}

/// Steps 8-lane stereo (`4L + 4R`) Atom `D` lanes with vertical `vec4_L <-> vec4_R` `stereo_link`
/// (`0` horizontal SIMD lane shuffles, `0.000 dB` L/R gain mismatch when `stereo_link == 1.0`,
/// `0 ULP` L->R audio crosstalk on silent channel when `b_dyn == 0`, and `0-ULP` parity with
/// [`step_dyn_d_vec4`] on centered mono inputs; `ref[dsp.router.stereo-link-detector]`).
#[inline(always)]
pub fn step_dyn_d_stereo8<S: StereoVec8>(
    u: S,
    p_carrier: S,
    e_state: &mut S,
    params: &DynDParams4<S::Half>,
) -> (S, S) {
    let p = params.clamped();
    let one = S::Half::splat(1.0);
    let half = S::Half::splat(0.5);
    let rail = S::Half::splat(DYN_D_SAFETY_RAIL);
    let neg_rail = S::Half::splat(-DYN_D_SAFETY_RAIL);
    let max_car = S::Half::splat(MAX_DYN_D_CARRIER);
    let neg_max_car = S::Half::splat(-MAX_DYN_D_CARRIER);

    let (u_l_raw, u_r_raw) = u.into_lr();
    let (p_l_raw, p_r_raw) = p_carrier.into_lr();
    let (e_prev_l, e_prev_r) = e_state.into_lr();

    let u_l = u_l_raw.flush_recursive_state().clamp(neg_rail, rail);
    let u_r = u_r_raw.flush_recursive_state().clamp(neg_rail, rail);
    let p_l = p_l_raw.flush_recursive_state().clamp(neg_max_car, max_car);
    let p_r = p_r_raw.flush_recursive_state().clamp(neg_max_car, max_car);

    let r_l = smooth_full_wave_rect_vec4(u_l);
    let r_r = smooth_full_wave_rect_vec4(u_r);

    // Exact 0-ULP vertical vec4_L <-> vec4_R stereo link:
    // - stereo_link == 1.0 -> select r_mid directly (0-ULP L/R match for all L/R ratios)
    // - stereo_link == 0.0 -> r_l + 0 * (r_mid - r_l) == r_l (0-ULP zero crosstalk)
    // - u_l == u_r -> r_mid == r_l -> r_mid - r_l == 0 -> 0-ULP parity with mono KernelVec4
    let r_mid = r_l.add(r_r).mul(half);
    let r_link_l = S::Half::select_le(
        one,
        p.stereo_link,
        r_mid,
        r_l.fma(p.stereo_link, r_mid.sub(r_l)),
    );
    let r_link_r = S::Half::select_le(
        one,
        p.stereo_link,
        r_mid,
        r_r.fma(p.stereo_link, r_mid.sub(r_r)),
    );

    let drive_l = p.beta_signed.mul(u_l).fma(p.beta_rect, r_link_l);
    let drive_r = p.beta_signed.mul(u_r).fma(p.beta_rect, r_link_r);

    let one_m_alpha = one.sub(p.alpha);
    let ep_l = e_prev_l.flush_recursive_state();
    let ep_r = e_prev_r.flush_recursive_state();
    let e_lin_l = p.alpha.mul(ep_l).fma(one_m_alpha, drive_l);
    let e_lin_r = p.alpha.mul(ep_r).fma(one_m_alpha, drive_r);
    let (phi_l, _) = soft_rect_quartic_vec4(drive_l.sub(ep_l));
    let (phi_r, _) = soft_rect_quartic_vec4(drive_r.sub(ep_r));
    let e_new_l = e_lin_l
        .fma(p.delta_alpha, phi_l)
        .clamp(neg_rail, rail)
        .flush_recursive_state();
    let e_new_r = e_lin_r
        .fma(p.delta_alpha, phi_r)
        .clamp(neg_rail, rail)
        .flush_recursive_state();
    let e_new = S::from_lr(e_new_l, e_new_r);
    *e_state = e_new;

    let g_vca_l = eval_unified_log_knee_vca_lanes_vec4(e_new_l, &p.vca);
    let g_vca_r = eval_unified_log_knee_vca_lanes_vec4(e_new_r, &p.vca);
    let am_l = one.fma(p.w_p, p_l);
    let am_r = one.fma(p.w_p, p_r);

    let d_l = g_vca_l
        .mul(am_l)
        .mul(u_l)
        .fma(p.b_dyn, e_new_l)
        .clamp(neg_rail, rail)
        .flush_recursive_state();
    let d_r = g_vca_r
        .mul(am_r)
        .mul(u_r)
        .fma(p.b_dyn, e_new_r)
        .clamp(neg_rail, rail)
        .flush_recursive_state();
    (S::from_lr(d_l, d_r), e_new)
}

/// Computes stereo-symmetric `D_0 -> q_env[0..4]` contribution `0.5 * (|e_{0,L}| + |e_{0,R}|)`
/// (`ref[dsp.op-m.ctrl.engine]`).
#[inline(always)]
#[must_use]
pub fn dyn_d_stereo_sym_env<S: StereoVec8>(e: S) -> S::Half {
    let (el, er) = e.into_lr();
    el.abs().add(er.abs()).mul(S::Half::splat(0.5))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::{GpuVec4, InterleavedStereo8};
    use proptest::prelude::*;

    /// verify[dsp.op-n.core.matryoshka-blocks]
    /// verify[dsp.router.stereo-link-detector]
    /// verify[arch.fp.range-saturation]
    #[test]
    fn test_dyn_d_identity_zero_dc_stereo_link_crosstalk_comp_gate_and_extremes() {
        // 1. Exact 0-ULP identity & Zero-DC +0.0.
        let id = DynDParams4::<GpuVec4>::identity();
        let mut e_st = InterleavedStereo8::<GpuVec4>::zero();
        let x = InterleavedStereo8::load_lr(&[0.5, -1.25, 2.0, -0.125], &[-0.75, 0.25, -1.5, 0.5]);
        let (d_id, e_id) = step_dyn_d_stereo8(x, InterleavedStereo8::splat(0.7), &mut e_st, &id);
        assert_eq!(
            d_id.left.to_array().map(f32::to_bits),
            x.left.to_array().map(f32::to_bits)
        );
        assert_eq!(
            d_id.right.to_array().map(f32::to_bits),
            x.right.to_array().map(f32::to_bits)
        );
        assert_eq!(e_id.left.to_array().map(f32::to_bits), [0; 4]);
        assert_eq!(e_id.right.to_array().map(f32::to_bits), [0; 4]);

        // 2. stereo_link == 1.0 -> 0-ULP L/R envelope match and 0-ULP L->R audio crosstalk on silent R.
        let comp_vca = UnifiedLogKneeVcaParams {
            theta_lin: 0.05,
            c_knee: 0.02,
            l_scale: -4.0,
            slope: 1.5,
            b_makeup: 0.0,
        };
        let linked_params = DynDParams4 {
            alpha: GpuVec4::splat(0.9),
            delta_alpha: GpuVec4::zero(),
            beta_signed: GpuVec4::zero(),
            beta_rect: GpuVec4::splat(1.0),
            stereo_link: GpuVec4::splat(1.0),
            vca: UnifiedLogKneeVcaParamsVec4::from_scalar(&comp_vca),
            w_p: GpuVec4::zero(),
            b_dyn: GpuVec4::zero(),
        };
        let mut e_link = InterleavedStereo8::<GpuVec4>::zero();
        for _ in 0..16 {
            let (d, e) = step_dyn_d_stereo8(
                InterleavedStereo8::splat_lr(2.0, 0.0),
                InterleavedStereo8::zero(),
                &mut e_link,
                &linked_params,
            );
            // Envelopes on L and R match bit-for-bit (0.000 dB gain mismatch).
            assert_eq!(
                e.left.to_array().map(f32::to_bits),
                e.right.to_array().map(f32::to_bits)
            );
            // Silent R stays exact +0.0 (0 ULP L->R audio crosstalk).
            assert_eq!(d.right.to_array().map(f32::to_bits), [0; 4]);
            assert!(d.left.to_array()[0] > 0.0 && d.left.to_array()[0] < 2.0);
        }

        // 3. Downward expander/gate (slope < 0) attenuates quiet signals and opens on loud signals.
        let gate_vca = UnifiedLogKneeVcaParams {
            theta_lin: 0.0,
            c_knee: 1.0e-4,
            l_scale: 0.05_f32.log2(),
            slope: -2.0,
            b_makeup: -5.0,
        };
        let gate_params = DynDParams4 {
            alpha: GpuVec4::splat(0.5),
            delta_alpha: GpuVec4::zero(),
            beta_signed: GpuVec4::zero(),
            beta_rect: GpuVec4::splat(1.0),
            stereo_link: GpuVec4::zero(),
            vca: UnifiedLogKneeVcaParamsVec4::from_scalar(&gate_vca),
            w_p: GpuVec4::splat(0.5),
            b_dyn: GpuVec4::zero(),
        };
        let mut e_q = GpuVec4::zero();
        let (d_quiet, _) = step_dyn_d_vec4(
            GpuVec4::splat(0.01),
            GpuVec4::zero(),
            &mut e_q,
            &gate_params,
        );
        let mut e_l = GpuVec4::zero();
        let (d_loud, _) =
            step_dyn_d_vec4(GpuVec4::splat(1.0), GpuVec4::zero(), &mut e_l, &gate_params);
        assert!(d_quiet.to_array()[0] / 0.01 < 0.05);
        assert!(d_loud.to_array()[0] > 0.5);

        // 4. P -> D AM/ring-mod scaling and ±1e9 / NaN finite rail safety.
        let mut e_am = GpuVec4::zero();
        let (d_am, _) = step_dyn_d_vec4(
            GpuVec4::splat(1.0),
            GpuVec4::splat(2.0),
            &mut e_am,
            &gate_params,
        );
        assert!((d_am.to_array()[0] - 2.0 * d_loud.to_array()[0]).abs() < 1.0e-5);

        let mut e_ext = InterleavedStereo8::<GpuVec4>::zero();
        let (d_ext, e_ext_out) = step_dyn_d_stereo8(
            InterleavedStereo8::load_lr(
                &[-1.0e9, 1.0e9, f32::NAN, f32::INFINITY],
                &[100.0, -100.0, f32::NEG_INFINITY, -0.0],
            ),
            InterleavedStereo8::splat_lr(1.0e9, f32::NAN),
            &mut e_ext,
            &linked_params,
        );
        for v in [d_ext.left, d_ext.right, e_ext_out.left, e_ext_out.right] {
            assert!(v.to_array().iter().all(|val| val.is_finite()));
        }
        assert!(
            dyn_d_stereo_sym_env(e_ext_out)
                .to_array()
                .iter()
                .all(|&v| v >= 0.0)
        );
    }

    proptest! {
        #[test]
        fn prop_dyn_d_mono_matches_centered_stereo_0ulp_and_zero_dc(
            u_arr in prop::array::uniform4(-100.0_f32..100.0_f32),
            p_arr in prop::array::uniform4(-2.0_f32..2.0_f32),
            link in 0.0_f32..=1.0_f32,
        ) {
            let vca = UnifiedLogKneeVcaParams {
                theta_lin: 0.02,
                c_knee: 0.05,
                l_scale: -2.0,
                slope: 0.75,
                b_makeup: 0.25,
            };
            let params = DynDParams4 {
                alpha: GpuVec4::from_array([0.85, 0.92, 0.97, 0.5]),
                delta_alpha: GpuVec4::from_array([0.35, 0.0, 0.62, 0.25]),
                beta_signed: GpuVec4::from_array([0.2, -0.3, 0.0, 0.15]),
                beta_rect: GpuVec4::from_array([0.8, 0.5, 1.0, 0.6]),
                stereo_link: GpuVec4::splat(link),
                vca: UnifiedLogKneeVcaParamsVec4::from_scalar(&vca),
                w_p: GpuVec4::from_array([0.25, -0.5, 0.1, 0.0]),
                b_dyn: GpuVec4::from_array([0.4, -0.2, 0.0, 0.3]),
            };
            let mut e_m = GpuVec4::zero();
            let mut e_s = InterleavedStereo8::<GpuVec4>::zero();
            let u_v = GpuVec4::from_array(u_arr);
            let p_v = GpuVec4::from_array(p_arr);
            let (dm, em) = step_dyn_d_vec4(u_v, p_v, &mut e_m, &params);
            let (ds, es) = step_dyn_d_stereo8(
                InterleavedStereo8::from_lr(u_v, u_v),
                InterleavedStereo8::from_lr(p_v, p_v),
                &mut e_s,
                &params,
            );
            prop_assert_eq!(ds.left.to_array().map(f32::to_bits), dm.to_array().map(f32::to_bits));
            prop_assert_eq!(ds.right.to_array().map(f32::to_bits), dm.to_array().map(f32::to_bits));
            prop_assert_eq!(es.left.to_array().map(f32::to_bits), em.to_array().map(f32::to_bits));
            prop_assert_eq!(es.right.to_array().map(f32::to_bits), em.to_array().map(f32::to_bits));
        }
    }

    /// verify[dsp.op-n.core.matryoshka-blocks]
    /// verify[dsp.op-n.commuted.dc-equilibrium]
    #[test]
    fn test_asymmetric_paralru_10ms_attack_1500ms_release_and_contraction_bounds() {
        let fs_core = 96_000.0_f64;
        let alpha_atk = (-1.0_f64 / (0.010 * fs_core)).exp() as f32;
        let alpha_rel = (-1.0_f64 / (1.500 * fs_core)).exp() as f32;
        let delta_alpha = (alpha_rel - alpha_atk).max(0.0);

        let params = DynDParams4 {
            alpha: GpuVec4::splat(alpha_rel),
            delta_alpha: GpuVec4::splat(delta_alpha),
            beta_signed: GpuVec4::zero(),
            beta_rect: GpuVec4::splat(1.0),
            stereo_link: GpuVec4::zero(),
            vca: UnifiedLogKneeVcaParamsVec4::idle(),
            w_p: GpuVec4::zero(),
            b_dyn: GpuVec4::zero(),
        };

        // Clamping ensures delta_alpha <= alpha <= MAX_PARALRU_R_F32.
        let over = DynDParams4 {
            alpha: GpuVec4::splat(0.4),
            delta_alpha: GpuVec4::splat(0.9),
            ..DynDParams4::identity()
        }
        .clamped();
        assert_eq!(over.delta_alpha.to_array(), [0.4; 4]);

        // Step up from 0 -> 1.0: reaches (1 - e^-1) in ~10 ms (960 subsamples @ 96 kHz).
        let mut e = GpuVec4::zero();
        let target_atk = 1.0_f32 - (-1.0_f32).exp();
        let mut atk_samples = 0_usize;
        for m in 1..=20_000 {
            let (_, en) = step_dyn_d_vec4(GpuVec4::splat(1.0), GpuVec4::zero(), &mut e, &params);
            let val = en.to_array()[0];
            if atk_samples == 0 && val >= target_atk {
                atk_samples = m;
            }
        }
        let atk_ms = (atk_samples as f64) * 1_000.0 / fs_core;
        assert!(
            (atk_ms - 10.0).abs() < 0.25,
            "expected ~10 ms attack, got {atk_ms:.3} ms ({atk_samples} subsamples)"
        );
        // Inside z < 2*eps (0.002), the C^2 transition blends smoothly toward tau_rel (1.5 s),
        // so after 208 ms (20.8 * tau_atk) e sits within 2*eps of drive_dc, and drive_dc itself
        // is an exact fixed point (z = 0 => phi_quartic(0) = 0).
        let drive_dc = smooth_full_wave_rect_vec4(GpuVec4::splat(1.0)).to_array()[0];
        assert!(
            (e.to_array()[0] - drive_dc).abs() < 2.0e-3,
            "expected attack settle within 2*eps of {drive_dc}, got {}",
            e.to_array()[0]
        );
        let mut e_eq = GpuVec4::splat(drive_dc);
        for _ in 0..1_000 {
            let _ = step_dyn_d_vec4(GpuVec4::splat(1.0), GpuVec4::zero(), &mut e_eq, &params);
        }
        assert!(
            (e_eq.to_array()[0] - drive_dc).abs() < 1.0e-6,
            "expected exact DC fixed point {drive_dc}, got {}",
            e_eq.to_array()[0]
        );

        // Step down to 0.0: decays to e^-1 of plateau in ~1,500 ms (144,000 subsamples @ 96 kHz).
        let start_val = e.to_array()[0];
        let target_rel = start_val * (-1.0_f32).exp();
        let mut rel_samples = 0_usize;
        for m in 1..=200_000 {
            let (_, en) = step_dyn_d_vec4(GpuVec4::zero(), GpuVec4::zero(), &mut e, &params);
            let val = en.to_array()[0];
            if rel_samples == 0 && val <= target_rel {
                rel_samples = m;
                break;
            }
        }
        let rel_ms = (rel_samples as f64) * 1_000.0 / fs_core;
        assert!(
            (rel_ms - 1_500.0).abs() < 15.0,
            "expected ~1500 ms release, got {rel_ms:.2} ms ({rel_samples} subsamples)"
        );

        // Per-step Jacobian de[m]/de[m-1] strictly inside [alpha_atk, alpha_rel] subset [0, 1).
        for &u_val in &[0.0_f32, 0.25, 0.5, 0.501, 1.0, 2.5] {
            let e0 = 0.5_f32;
            let eps = 1.0e-4_f32;
            let mut ep = GpuVec4::splat(e0 + eps);
            let mut em = GpuVec4::splat(e0 - eps);
            let (_, yp) = step_dyn_d_vec4(GpuVec4::splat(u_val), GpuVec4::zero(), &mut ep, &params);
            let (_, ym) = step_dyn_d_vec4(GpuVec4::splat(u_val), GpuVec4::zero(), &mut em, &params);
            let jac = (yp.to_array()[0] - ym.to_array()[0]) / (2.0 * eps);
            assert!(
                jac >= alpha_atk - 5.0e-3 && jac <= alpha_rel + 5.0e-3,
                "Jacobian out of [alpha_atk={alpha_atk}, alpha_rel={alpha_rel}] at u={u_val}: {jac}"
            );
        }

        // Exact 0-ULP legacy identity when delta_alpha == 0.0.
        let p_sym = DynDParams4 {
            alpha: GpuVec4::splat(0.875),
            delta_alpha: GpuVec4::zero(),
            beta_signed: GpuVec4::splat(0.2),
            beta_rect: GpuVec4::splat(0.8),
            stereo_link: GpuVec4::zero(),
            vca: UnifiedLogKneeVcaParamsVec4::idle(),
            w_p: GpuVec4::zero(),
            b_dyn: GpuVec4::zero(),
        };
        let mut e_cur = GpuVec4::splat(0.15);
        let mut e_ref = 0.15_f32;
        for &u in &[0.8_f32, -0.4, 0.0, 1.25, -0.9] {
            let (_, en) = step_dyn_d_vec4(GpuVec4::splat(u), GpuVec4::zero(), &mut e_cur, &p_sym);
            let rect = smooth_full_wave_rect_vec4(GpuVec4::splat(u)).to_array()[0];
            let drive = 0.2 * u + 0.8 * rect;
            e_ref = crate::simd::canonicalize_zero_f32_bits(0.875 * e_ref + 0.125 * drive);
            assert_eq!(en.to_array()[0].to_bits(), e_ref.to_bits());
        }
    }
}
