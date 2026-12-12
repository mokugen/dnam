//! Unified `SONA v5.0` Atom `L` 4-lane linear time-varying (LTV) passive `2x2` ZDF `TPT-SVF`
//! supporting causal audio-rate cutoff modulation `g_eff = g * exp2_clamped5(w_g * e + w_p * p_carrier)`
//! and passive damping `k_eff = k + w_k * max(e, 0)` (`ADR-0030`,
//! `ref[dsp.op-m.recurrence.symplectic]`, `ref[arch.operators.differentiability]`).
//!
//! Strictly `#![no_std]`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`, and
//! `spirv-unknown-naga-wgsl`-clean.

use crate::simd::{
    KernelVec4, StereoVec8, canonicalize_zero_f32_bits, exp2_clamped5_f32, scalar_rcp_ge1_nr2_f32,
};

use super::tone_folded::SonaToneFolded3;
use super::{MIN_TPT_G, TptSvfCoeffs4, TptSvfOutputs, step_tpt_svf_vec4};

/// Upper clamp bound for `TPT-SVF` prewarped tangent gain `g_eff` (`64.0`).
pub const MAX_LTV_TPT_G: f32 = 64.0;

/// Upper clamp bound for base passive damping `k_base` (`8.0`).
pub const MAX_LTV_TPT_K_BASE: f32 = 8.0;

/// Upper clamp bound for envelope damping sensitivity `w_k` (`16.0`).
pub const MAX_LTV_TPT_W_K: f32 = 16.0;

/// Upper clamp bound for effective passive damping `k_eff` (`64.0`).
pub const MAX_LTV_TPT_K_EFF: f32 = 64.0;

/// Magnitude clamp for audio-rate cutoff octave weights `w_g` and `w_p` (`5.0`).
pub const MAX_LTV_OCT_WEIGHT: f32 = 5.0;

/// Magnitude clamp for causal envelope and carrier inputs entering octave exponent (`64.0`).
pub const MAX_LTV_MOD_INPUT: f32 = 64.0;

const _: () = assert!(MIN_TPT_G > 0.0 && MAX_LTV_TPT_G == 64.0);
const _: () = assert!(MAX_LTV_TPT_K_BASE == 8.0 && MAX_LTV_TPT_K_EFF == 64.0);

/// Four-lane parameters for unified `SONA v5.0` LTV `TPT-SVF` Atom `L`
/// (`ref[dsp.op-m.recurrence.symplectic]`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TptSvfLtvParams4<V: KernelVec4> {
    /// Base prewarped cutoff tangent `g_base in [MIN_TPT_G, 64.0]`.
    pub g_base: V,
    /// Base passive damping `k_base in [0.0, 8.0]`.
    pub k_base: V,
    /// Causal prior-cell envelope cutoff modulation weight `w_g in [-5.0, 5.0]`.
    pub w_g: V,
    /// Pooled `P` carrier cutoff modulation weight `w_p in [-5.0, 5.0]`.
    pub w_p: V,
    /// Causal prior-cell positive-envelope passive damping weight `w_k in [0.0, 16.0]`.
    pub w_k: V,
}

impl<V: KernelVec4> TptSvfLtvParams4<V> {
    /// Constructs unmodulated LTI parameters (`w_g = w_p = w_k = 0.0`).
    #[inline(always)]
    #[must_use]
    pub fn lti(g_base: V, k_base: V) -> Self {
        Self {
            g_base,
            k_base,
            w_g: V::zero(),
            w_p: V::zero(),
            w_k: V::zero(),
        }
    }

    /// Clamps every parameter lane into its unconditional passive domain (mapping `NaN` cleanly).
    #[inline(always)]
    #[must_use]
    pub fn clamped(self) -> Self {
        let zero = V::zero();
        let max_fin = V::splat(f32::MAX);
        let min_g = V::splat(MIN_TPT_G);
        let max_g = V::splat(MAX_LTV_TPT_G);
        let max_k = V::splat(MAX_LTV_TPT_K_BASE);
        let max_w = V::splat(MAX_LTV_OCT_WEIGHT);
        let neg_max_w = V::splat(-MAX_LTV_OCT_WEIGHT);
        let max_wk = V::splat(MAX_LTV_TPT_W_K);
        Self {
            g_base: V::select_le(self.g_base.abs(), max_fin, self.g_base, min_g)
                .clamp(min_g, max_g),
            k_base: V::select_le(self.k_base.abs(), max_fin, self.k_base, zero).clamp(zero, max_k),
            w_g: V::select_le(self.w_g.abs(), max_fin, self.w_g, zero).clamp(neg_max_w, max_w),
            w_p: V::select_le(self.w_p.abs(), max_fin, self.w_p, zero).clamp(neg_max_w, max_w),
            w_k: V::select_le(self.w_k.abs(), max_fin, self.w_k, zero).clamp(zero, max_wk),
        }
    }
}

/// Evaluates audio-rate LTV `TPT-SVF` coefficients assuming `p` is already
/// [`TptSvfLtvParams4::clamped`] (`0-ULP` identical to [`eval_tpt_svf_ltv_coeffs_vec4`]).
#[inline(always)]
#[must_use]
pub(crate) fn eval_tpt_svf_ltv_coeffs_preclamped_vec4<V: KernelVec4>(
    p: &TptSvfLtvParams4<V>,
    e_prev: V,
    p_carrier: V,
) -> TptSvfCoeffs4<V> {
    let zero = V::zero();
    let max_mod = V::splat(MAX_LTV_MOD_INPUT);
    let neg_max_mod = V::splat(-MAX_LTV_MOD_INPUT);
    let e_c = e_prev.flush_recursive_state().clamp(neg_max_mod, max_mod);
    let p_c = p_carrier
        .flush_recursive_state()
        .clamp(neg_max_mod, max_mod);

    let oct = p.w_g.mul(e_c).fma(p.w_p, p_c);
    let g_eff = p
        .g_base
        .mul(oct.exp2_clamped5())
        .clamp(V::splat(MIN_TPT_G), V::splat(MAX_LTV_TPT_G));
    let e_pos = e_c.max(zero);
    let k_eff = p
        .k_base
        .fma(p.w_k, e_pos)
        .clamp(zero, V::splat(MAX_LTV_TPT_K_EFF));
    TptSvfCoeffs4::from_gk(g_eff, k_eff)
}

/// Evaluates audio-rate LTV `TPT-SVF` coefficients `(a1, a2, a3, k_eff, 2*k_eff)` from causal
/// envelope `e_prev` and pooled `P` carrier `p_carrier` (`0 FDIV`, `0 libm`, unconditionally
/// passive `||A_tpt||_2 <= 1`; `ref[dsp.op-m.recurrence.symplectic]`).
#[inline(always)]
#[must_use]
pub fn eval_tpt_svf_ltv_coeffs_vec4<V: KernelVec4>(
    params: &TptSvfLtvParams4<V>,
    e_prev: V,
    p_carrier: V,
) -> TptSvfCoeffs4<V> {
    let p = params.clamped();
    eval_tpt_svf_ltv_coeffs_preclamped_vec4(&p, e_prev, p_carrier)
}

/// Advances 4 unified LTV `TPT-SVF` modes in a `KernelVec4` register
/// (`ref[dsp.op-m.recurrence.symplectic]`).
#[inline(always)]
pub fn step_tpt_svf_ltv_vec4<V: KernelVec4>(
    u: V,
    e_prev: V,
    p_carrier: V,
    s1: &mut V,
    s2: &mut V,
    params: &TptSvfLtvParams4<V>,
) -> TptSvfOutputs<V> {
    let u_c = u.flush_recursive_state();
    let coeffs = eval_tpt_svf_ltv_coeffs_vec4(params, e_prev, p_carrier);
    step_tpt_svf_vec4(u_c, s1, s2, &coeffs)
}

/// Advances 8-lane stereo (`4L + 4R`) unified LTV `TPT-SVF` states in `StereoVec8`, supporting
/// independent L/R envelope modulation while preserving `0-ULP` parity with [`step_tpt_svf_ltv_vec4`]
/// (`ref[dsp.op-n.core.stereo-simd]`).
#[inline(always)]
pub fn step_tpt_svf_ltv_stereo8<S: StereoVec8>(
    u: S,
    e_prev: S,
    p_carrier: S,
    s1: &mut S,
    s2: &mut S,
    params: &TptSvfLtvParams4<S::Half>,
) -> TptSvfOutputs<S> {
    let (u_l, u_r) = u.into_lr();
    let (e_l, e_r) = e_prev.into_lr();
    let (p_l, p_r) = p_carrier.into_lr();
    let (mut s1_l, mut s1_r) = s1.into_lr();
    let (mut s2_l, mut s2_r) = s2.into_lr();
    let out_l = step_tpt_svf_ltv_vec4(u_l, e_l, p_l, &mut s1_l, &mut s2_l, params);
    let out_r = step_tpt_svf_ltv_vec4(u_r, e_r, p_r, &mut s1_r, &mut s2_r, params);
    *s1 = S::from_lr(s1_l, s1_r);
    *s2 = S::from_lr(s2_l, s2_r);
    TptSvfOutputs {
        lp: S::from_lr(out_l.lp, out_r.lp),
        bp: S::from_lr(out_l.bp, out_r.bp),
        hp: S::from_lr(out_l.hp, out_r.hp),
        ap: S::from_lr(out_l.ap, out_r.ap),
    }
}

/// Advances 4 unified LTV `TPT-SVF` modes and evaluates the 3-tap folded tone mix
/// `y = c_lp * lp + c_bp * bp + c_u * u`, returning `(y, taps)` (`0-ULP` identity when
/// `c_lp == 0, c_bp == 0, c_u == 1`).
#[inline(always)]
pub fn step_tpt_svf_ltv_folded_vec4<V: KernelVec4>(
    u: V,
    e_prev: V,
    p_carrier: V,
    s1: &mut V,
    s2: &mut V,
    params: &TptSvfLtvParams4<V>,
    tone: &SonaToneFolded3<V>,
) -> (V, TptSvfOutputs<V>) {
    let u_c = u.flush_recursive_state();
    let taps = step_tpt_svf_ltv_vec4(u_c, e_prev, p_carrier, s1, s2, params);
    let y = tone
        .c_u
        .mul(u_c)
        .fma(tone.c_lp, taps.lp)
        .fma(tone.c_bp, taps.bp)
        .flush_recursive_state();
    (y, taps)
}

/// Advances 8-lane stereo LTV `TPT-SVF` modes and evaluates the 3-tap folded tone mix,
/// returning `(y, taps)` with `0-ULP` parity against [`step_tpt_svf_ltv_folded_vec4`].
#[inline(always)]
pub fn step_tpt_svf_ltv_folded_stereo8<S: StereoVec8>(
    u: S,
    e_prev: S,
    p_carrier: S,
    s1: &mut S,
    s2: &mut S,
    params: &TptSvfLtvParams4<S::Half>,
    tone: &SonaToneFolded3<S::Half>,
) -> (S, TptSvfOutputs<S>) {
    let (u_l, u_r) = u.into_lr();
    let (e_l, e_r) = e_prev.into_lr();
    let (p_l, p_r) = p_carrier.into_lr();
    let (mut s1_l, mut s1_r) = s1.into_lr();
    let (mut s2_l, mut s2_r) = s2.into_lr();
    let (y_l, t_l) =
        step_tpt_svf_ltv_folded_vec4(u_l, e_l, p_l, &mut s1_l, &mut s2_l, params, tone);
    let (y_r, t_r) =
        step_tpt_svf_ltv_folded_vec4(u_r, e_r, p_r, &mut s1_r, &mut s2_r, params, tone);
    *s1 = S::from_lr(s1_l, s1_r);
    *s2 = S::from_lr(s2_l, s2_r);
    (
        S::from_lr(y_l, y_r),
        TptSvfOutputs {
            lp: S::from_lr(t_l.lp, t_r.lp),
            bp: S::from_lr(t_l.bp, t_r.bp),
            hp: S::from_lr(t_l.hp, t_r.hp),
            ap: S::from_lr(t_l.ap, t_r.ap),
        },
    )
}

/// Exact scalar reverse-mode adjoint sensitivities of one unified LTV `TPT-SVF` step
/// (`ref[arch.operators.differentiability]`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TptSvfLtvStepAdjoint {
    pub adj_u: f32,
    pub adj_s1_prev: f32,
    pub adj_s2_prev: f32,
    pub adj_e_prev: f32,
    pub adj_p_carrier: f32,
    pub adj_g_base: f32,
    pub adj_k_base: f32,
    pub adj_w_g: f32,
    pub adj_w_p: f32,
    pub adj_w_k: f32,
}

/// Scalar input context for [`eval_tpt_svf_ltv_step_adjoint`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TptSvfLtvStepContext {
    pub u: f32,
    pub s1_prev: f32,
    pub s2_prev: f32,
    pub e_prev: f32,
    pub p_carrier: f32,
    pub g_base: f32,
    pub k_base: f32,
    pub w_g: f32,
    pub w_p: f32,
    pub w_k: f32,
}

/// Upstream loss adjoints entering one LTV `TPT-SVF` step `(lp, bp, hp, s1_next, s2_next)`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TptSvfLtvOutAdjoint {
    pub adj_lp: f32,
    pub adj_bp: f32,
    pub adj_hp: f32,
    pub adj_s1_next: f32,
    pub adj_s2_next: f32,
}

/// Evaluates exact zero-`FDIV` reverse-mode gradients of one unified LTV `TPT-SVF` step
/// (`ref[arch.operators.differentiability]`).
#[inline]
#[must_use]
pub fn eval_tpt_svf_ltv_step_adjoint(
    ctx: &TptSvfLtvStepContext,
    out_adj: &TptSvfLtvOutAdjoint,
) -> TptSvfLtvStepAdjoint {
    let u = canonicalize_zero_f32_bits(ctx.u);
    let s1 = canonicalize_zero_f32_bits(ctx.s1_prev);
    let s2 = canonicalize_zero_f32_bits(ctx.s2_prev);
    let e_c = canonicalize_zero_f32_bits(ctx.e_prev).clamp(-MAX_LTV_MOD_INPUT, MAX_LTV_MOD_INPUT);
    let p_c =
        canonicalize_zero_f32_bits(ctx.p_carrier).clamp(-MAX_LTV_MOD_INPUT, MAX_LTV_MOD_INPUT);
    let g_base = ctx.g_base.clamp(MIN_TPT_G, MAX_LTV_TPT_G);
    let k_base = ctx.k_base.clamp(0.0, MAX_LTV_TPT_K_BASE);
    let w_g = ctx.w_g.clamp(-MAX_LTV_OCT_WEIGHT, MAX_LTV_OCT_WEIGHT);
    let w_p = ctx.w_p.clamp(-MAX_LTV_OCT_WEIGHT, MAX_LTV_OCT_WEIGHT);
    let w_k = ctx.w_k.clamp(0.0, MAX_LTV_TPT_W_K);

    let oct_raw = w_g * e_c + w_p * p_c;
    let oct_open = (-5.0..=5.0).contains(&oct_raw);
    let g_scale = exp2_clamped5_f32(oct_raw);
    let g_eff_raw = g_base * g_scale;
    let g_open = (MIN_TPT_G..=MAX_LTV_TPT_G).contains(&g_eff_raw);
    let g = g_eff_raw.clamp(MIN_TPT_G, MAX_LTV_TPT_G);

    let e_pos_open = e_c > 0.0;
    let e_pos = if e_pos_open { e_c } else { 0.0 };
    let k_eff_raw = k_base + w_k * e_pos;
    let k_open = (0.0..=MAX_LTV_TPT_K_EFF).contains(&k_eff_raw);
    let k = k_eff_raw.clamp(0.0, MAX_LTV_TPT_K_EFF);

    let a1 = scalar_rcp_ge1_nr2_f32(1.0 + g * (g + k));
    let a2 = g * a1;
    let a3 = g * a2;
    let v3 = u - s2;
    let v1 = a1 * s1 + a2 * v3;

    // Backprop through hp = u - k * v1 - v2, s1_next = 2 * v1 - s1, s2_next = 2 * v2 - s2.
    let adj_v1 = out_adj.adj_bp - k * out_adj.adj_hp + 2.0 * out_adj.adj_s1_next;
    let adj_v2 = out_adj.adj_lp - out_adj.adj_hp + 2.0 * out_adj.adj_s2_next;

    let adj_v3 = a2 * adj_v1 + a3 * adj_v2;
    let adj_u = out_adj.adj_hp + adj_v3;
    let adj_s1_prev = a1 * adj_v1 + a2 * adj_v2 - out_adj.adj_s1_next;
    let adj_s2_prev = adj_v2 - adj_v3 - out_adj.adj_s2_next;

    let adj_a1 = s1 * adj_v1;
    let adj_a2 = v3 * adj_v1 + s1 * adj_v2;
    let adj_a3 = v3 * adj_v2;

    // Chain rule through a3 = g * a2, a2 = g * a1, a1 = 1 / (1 + g * (g + k)).
    let adj_a2_tot = adj_a2 + g * adj_a3;
    let adj_a1_tot = adj_a1 + g * adj_a2_tot;
    let da1_dg = -a1 * a1 * (2.0 * g + k);
    let da1_dk = -a1 * a1 * g;

    let adj_g_eff = a2 * adj_a3 + a1 * adj_a2_tot + da1_dg * adj_a1_tot;
    let adj_k_eff = -v1 * out_adj.adj_hp + da1_dk * adj_a1_tot;

    let g_gate = if g_open { adj_g_eff } else { 0.0 };
    let adj_g_base = g_gate * g_scale;
    let adj_oct = if oct_open {
        g_gate * g_eff_raw * core::f32::consts::LN_2
    } else {
        0.0
    };

    let k_gate = if k_open { adj_k_eff } else { 0.0 };
    let adj_k_base = k_gate;
    let adj_w_k = k_gate * e_pos;
    let adj_e_from_k = if e_pos_open { k_gate * w_k } else { 0.0 };

    TptSvfLtvStepAdjoint {
        adj_u,
        adj_s1_prev,
        adj_s2_prev,
        adj_e_prev: adj_oct * w_g + adj_e_from_k,
        adj_p_carrier: adj_oct * w_p,
        adj_g_base,
        adj_k_base,
        adj_w_g: adj_oct * e_c,
        adj_w_p: adj_oct * p_c,
        adj_w_k,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::{GpuVec4, InterleavedStereo8};
    use proptest::prelude::*;

    fn ltv_step_f64_oracle(ctx: &TptSvfLtvStepContext) -> (f64, f64, f64, f64, f64) {
        let oct = (f64::from(ctx.w_g) * f64::from(ctx.e_prev)
            + f64::from(ctx.w_p) * f64::from(ctx.p_carrier))
        .clamp(-5.0, 5.0);
        let g = (f64::from(ctx.g_base) * 2.0_f64.powf(oct))
            .clamp(f64::from(MIN_TPT_G), f64::from(MAX_LTV_TPT_G));
        let k = (f64::from(ctx.k_base) + f64::from(ctx.w_k) * f64::from(ctx.e_prev).max(0.0))
            .clamp(0.0, f64::from(MAX_LTV_TPT_K_EFF));
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let v3 = f64::from(ctx.u) - f64::from(ctx.s2_prev);
        let v1 = a1 * f64::from(ctx.s1_prev) + a2 * v3;
        let v2 = f64::from(ctx.s2_prev) + a2 * f64::from(ctx.s1_prev) + a3 * v3;
        let s1_n = 2.0 * v1 - f64::from(ctx.s1_prev);
        let s2_n = 2.0 * v2 - f64::from(ctx.s2_prev);
        let hp = f64::from(ctx.u) - k * v1 - v2;
        (v2, v1, hp, s1_n, s2_n)
    }

    fn ltv_loss_f64(ctx: &TptSvfLtvStepContext, w: &TptSvfLtvOutAdjoint) -> f64 {
        let (lp, bp, hp, s1, s2) = ltv_step_f64_oracle(ctx);
        f64::from(w.adj_lp) * lp
            + f64::from(w.adj_bp) * bp
            + f64::from(w.adj_hp) * hp
            + f64::from(w.adj_s1_next) * s1
            + f64::from(w.adj_s2_next) * s2
    }

    /// verify[dsp.op-m.recurrence.symplectic]
    /// verify[arch.operators.differentiability]
    /// verify[arch.fp.range-saturation]
    #[test]
    fn test_ltv_tpt_svf_zero_dc_passivity_folded_identity_extremes_and_fd() {
        let params = TptSvfLtvParams4 {
            g_base: GpuVec4::from_array([0.08, 0.25, 0.75, 1.5]),
            k_base: GpuVec4::from_array([0.2, 0.5, 1.0, 1.414]),
            w_g: GpuVec4::from_array([0.4, -0.3, 0.25, 0.1]),
            w_p: GpuVec4::from_array([0.2, 0.5, -0.4, 0.3]),
            w_k: GpuVec4::from_array([0.5, 1.0, 0.25, 2.0]),
        };

        // 1. Exact Zero-DC +0.0 equilibrium and folded continuous identity.
        let mut s1 = InterleavedStereo8::<GpuVec4>::zero();
        let mut s2 = InterleavedStereo8::<GpuVec4>::zero();
        let (y_z, t_z) = step_tpt_svf_ltv_folded_stereo8(
            InterleavedStereo8::splat(-0.0),
            InterleavedStereo8::splat(-0.0),
            InterleavedStereo8::splat(0.5),
            &mut s1,
            &mut s2,
            &params,
            &SonaToneFolded3::direct_only(),
        );
        for v in [y_z, t_z.lp, t_z.bp, t_z.hp, t_z.ap, s1, s2] {
            let (vl, vr) = v.into_lr();
            assert_eq!(vl.to_array().map(f32::to_bits), [0; 4]);
            assert_eq!(vr.to_array().map(f32::to_bits), [0; 4]);
        }

        // 2. Unconditional passivity under arbitrary audio-rate modulation when u == 0.
        let mut ps1 = GpuVec4::from_array([0.8, -1.2, 0.5, -0.9]);
        let mut ps2 = GpuVec4::from_array([-0.6, 0.4, -1.1, 0.7]);
        let mut prev_e = [0.0_f32; 4];
        for lane in 0..4 {
            prev_e[lane] = ps1.to_array()[lane].powi(2) + ps2.to_array()[lane].powi(2);
        }
        for step in 0..32 {
            let env = GpuVec4::splat(0.2 + 0.1 * ((step % 7) as f32));
            let car = GpuVec4::splat(((step as f32) * 0.7).sin());
            let _ = step_tpt_svf_ltv_vec4(GpuVec4::zero(), env, car, &mut ps1, &mut ps2, &params);
            for lane in 0..4 {
                let cur_e = ps1.to_array()[lane].powi(2) + ps2.to_array()[lane].powi(2);
                assert!(
                    cur_e <= prev_e[lane] + 1.0e-5,
                    "passivity breach lane={lane} step={step}: {cur_e} > {}",
                    prev_e[lane]
                );
                prev_e[lane] = cur_e;
            }
        }

        // 3. ±100 / ±1e9 / NaN / ±Inf rail finite safety.
        let mut es1 = GpuVec4::zero();
        let mut es2 = GpuVec4::zero();
        let ext_u = GpuVec4::from_array([-1.0e9, 1.0e9, 100.0, f32::NAN]);
        let ext_e = GpuVec4::from_array([1.0e9, -1.0e9, f32::INFINITY, f32::NAN]);
        let ext_p = GpuVec4::from_array([-1.0e9, f32::NAN, 100.0, f32::NEG_INFINITY]);
        let ext_out = step_tpt_svf_ltv_vec4(ext_u, ext_e, ext_p, &mut es1, &mut es2, &params);
        for v in [ext_out.lp, ext_out.bp, ext_out.hp, ext_out.ap, es1, es2] {
            assert!(v.to_array().iter().all(|x| x.is_finite()));
        }

        // 4. Central-FD gradient accuracy < 1e-6 across all 10 LTV sensitivities.
        let ctx = TptSvfLtvStepContext {
            u: 0.65,
            s1_prev: -0.35,
            s2_prev: 0.42,
            e_prev: 0.55,
            p_carrier: -0.30,
            g_base: 0.45,
            k_base: 0.85,
            w_g: 0.60,
            w_p: -0.40,
            w_k: 0.75,
        };
        let out_adj = TptSvfLtvOutAdjoint {
            adj_lp: 0.7,
            adj_bp: -0.5,
            adj_hp: 0.35,
            adj_s1_next: -0.25,
            adj_s2_next: 0.85,
        };
        let g = eval_tpt_svf_ltv_step_adjoint(&ctx, &out_adj);
        let eps = 1.0e-6_f64;
        let check_fd = |name: &str, analytic: f32, mut f: Box<dyn FnMut(f64) -> f64>| {
            let fd = (f(eps) - f(-eps)) / (2.0 * eps);
            let rel = (f64::from(analytic) - fd).abs() / fd.abs().max(1.0);
            assert!(
                rel < 1.0e-6,
                "LTV FD mismatch on {name}: analytic={analytic}, fd={fd}, rel={rel}"
            );
        };
        let eval_at = |mut c_f64: [f64; 10]| -> f64 {
            let oct = (c_f64[7] * c_f64[3] + c_f64[8] * c_f64[4]).clamp(-5.0, 5.0);
            let g_e = (c_f64[5] * 2.0_f64.powf(oct)).clamp(1.0e-5, 64.0);
            let k_e = (c_f64[6] + c_f64[9] * c_f64[3].max(0.0)).clamp(0.0, 64.0);
            let a1 = 1.0 / (1.0 + g_e * (g_e + k_e));
            let a2 = g_e * a1;
            let a3 = g_e * a2;
            let v3 = c_f64[0] - c_f64[2];
            let v1 = a1 * c_f64[1] + a2 * v3;
            let v2 = c_f64[2] + a2 * c_f64[1] + a3 * v3;
            let s1_n = 2.0 * v1 - c_f64[1];
            let s2_n = 2.0 * v2 - c_f64[2];
            let hp = c_f64[0] - k_e * v1 - v2;
            let _ = &mut c_f64;
            f64::from(out_adj.adj_lp) * v2
                + f64::from(out_adj.adj_bp) * v1
                + f64::from(out_adj.adj_hp) * hp
                + f64::from(out_adj.adj_s1_next) * s1_n
                + f64::from(out_adj.adj_s2_next) * s2_n
        };
        let base = [
            f64::from(ctx.u),
            f64::from(ctx.s1_prev),
            f64::from(ctx.s2_prev),
            f64::from(ctx.e_prev),
            f64::from(ctx.p_carrier),
            f64::from(ctx.g_base),
            f64::from(ctx.k_base),
            f64::from(ctx.w_g),
            f64::from(ctx.w_p),
            f64::from(ctx.w_k),
        ];
        assert!((eval_at(base) - ltv_loss_f64(&ctx, &out_adj)).abs() < 1.0e-12);
        let fields = [
            ("u", g.adj_u, 0),
            ("s1_prev", g.adj_s1_prev, 1),
            ("s2_prev", g.adj_s2_prev, 2),
            ("e_prev", g.adj_e_prev, 3),
            ("p_carrier", g.adj_p_carrier, 4),
            ("g_base", g.adj_g_base, 5),
            ("k_base", g.adj_k_base, 6),
            ("w_g", g.adj_w_g, 7),
            ("w_p", g.adj_w_p, 8),
            ("w_k", g.adj_w_k, 9),
        ];
        for (name, val, idx) in fields {
            check_fd(
                name,
                val,
                Box::new(move |d| {
                    let mut p = base;
                    p[idx] += d;
                    eval_at(p)
                }),
            );
        }
    }

    proptest! {
        #[test]
        fn prop_ltv_tpt_svf_stereo8_matches_vec4_0ulp(
            u_l in prop::array::uniform4(-4.0_f32..4.0_f32),
            u_r in prop::array::uniform4(-4.0_f32..4.0_f32),
            e_l in prop::array::uniform4(-2.0_f32..2.0_f32),
            e_r in prop::array::uniform4(-2.0_f32..2.0_f32),
            p_l in prop::array::uniform4(-1.0_f32..1.0_f32),
            p_r in prop::array::uniform4(-1.0_f32..1.0_f32),
        ) {
            let params = TptSvfLtvParams4 {
                g_base: GpuVec4::from_array([0.1, 0.3, 0.8, 2.0]),
                k_base: GpuVec4::from_array([0.3, 0.7, 1.2, 0.5]),
                w_g: GpuVec4::from_array([0.5, -0.4, 0.3, -0.2]),
                w_p: GpuVec4::from_array([0.2, 0.6, -0.5, 0.1]),
                w_k: GpuVec4::from_array([0.4, 0.8, 0.2, 1.0]),
            };
            let mut s1_l = GpuVec4::zero();
            let mut s2_l = GpuVec4::zero();
            let mut s1_r = GpuVec4::zero();
            let mut s2_r = GpuVec4::zero();
            let mut s1_st = InterleavedStereo8::<GpuVec4>::zero();
            let mut s2_st = InterleavedStereo8::<GpuVec4>::zero();
            let o_l = step_tpt_svf_ltv_vec4(
                GpuVec4::from_array(u_l),
                GpuVec4::from_array(e_l),
                GpuVec4::from_array(p_l),
                &mut s1_l,
                &mut s2_l,
                &params,
            );
            let o_r = step_tpt_svf_ltv_vec4(
                GpuVec4::from_array(u_r),
                GpuVec4::from_array(e_r),
                GpuVec4::from_array(p_r),
                &mut s1_r,
                &mut s2_r,
                &params,
            );
            let o_st = step_tpt_svf_ltv_stereo8(
                InterleavedStereo8::load_lr(&u_l, &u_r),
                InterleavedStereo8::load_lr(&e_l, &e_r),
                InterleavedStereo8::load_lr(&p_l, &p_r),
                &mut s1_st,
                &mut s2_st,
                &params,
            );
            prop_assert_eq!(o_st.lp.into_lr().0.to_array().map(f32::to_bits), o_l.lp.to_array().map(f32::to_bits));
            prop_assert_eq!(o_st.lp.into_lr().1.to_array().map(f32::to_bits), o_r.lp.to_array().map(f32::to_bits));
            prop_assert_eq!(o_st.bp.into_lr().0.to_array().map(f32::to_bits), o_l.bp.to_array().map(f32::to_bits));
            prop_assert_eq!(o_st.bp.into_lr().1.to_array().map(f32::to_bits), o_r.bp.to_array().map(f32::to_bits));
            prop_assert_eq!(o_st.hp.into_lr().0.to_array().map(f32::to_bits), o_l.hp.to_array().map(f32::to_bits));
            prop_assert_eq!(o_st.hp.into_lr().1.to_array().map(f32::to_bits), o_r.hp.to_array().map(f32::to_bits));
        }
    }
}
