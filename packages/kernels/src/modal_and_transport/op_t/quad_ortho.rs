//! Orthogonal `Op-T` transport-tank quad feedback (`M_fb(alpha, beta)`, bipolar `g_loop`,
//! `eta_even` shimmer, `M_series` / `alpha_sum_fb` injection), unified `sigma_sat` cubic loop
//! saturation, continuous passive `freeze_mix` + `freeze_ortho_mix` recirculation, partitioned
//! Schroeder diffusion, and non-recirculating stereo wet DC blocker
//! (`ref[dsp.op-t.diffuser.recurrence]`, `ref[dsp.op-t.guard.bounded-history]`,
//! `ref[dsp.op-t.loop.convex-shimmer-freeze]`, `ref[dsp.op-t.ring.declaration]`).
//!
//! Strictly 32-bit, `#![no_std]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`.

mod schroeder_and_hold;

pub use schroeder_and_hold::{
    QUAD_FLAG_HAS_EXT, QUAD_FLAG_HOST_WRITE_LOCK, compute_freeze_r_hold_vec4,
    step_schroeder_allpass, step_schroeder_quad_vec4, step_we_hold_lag, step_we_hold_lag_u16,
    write_ring_with_freeze_f32, write_ring_with_we_f32,
};

use crate::simd::{
    DC_BLOCKER_5HZ_48K_F32, KernelVec4, MAX_LOOP_GAIN_F32, TANK_MAX_G_LIN_F32,
    TANK_MAX_SIGMA_SAT_F32, TANK_MAX_V_CEIL_F32, const_dc_blocker_pole_bits,
    scrub_and_flush_f32_bits,
};

/// Maximum finite `fp16` magnitude `65,504.0` used to saturate tank loop writebacks.
pub use crate::simd::FP16_FINITE_MAX_F32;

/// Minimum coercive soft-limit knee floor preventing subnormal or `0 * Inf` singularities.
const LOOP_LIMIT_MIN_SIGMA: f32 = 1.0e-4;

/// Maximum coercive soft-limit ceiling keeping `sigma * inv_sigma` strictly finite.
const LOOP_LIMIT_MAX_SIGMA: f32 = 1.0e12;

/// Minimum unified tank loop saturator ceiling `sigma_sat` (`1e-3`).
const MIN_SIGMA_SAT_F32: f32 = 1.0e-3;

/// Compile-time `2 / 3` factor for unity-slope cubic saturators.
const TWO_THIRDS: f32 = 2.0 / 3.0;

/// Default cold-precomputed `2 / (3 * TANK_MAX_SIGMA_SAT_F32)` fallback for `inv_sigma_23`.
const DEFAULT_INV_SIGMA_23_F32: f32 = 2.0 / (3.0 * TANK_MAX_SIGMA_SAT_F32);

/// Defensive upper clamp on `inv_sigma_23` covering `fp16`-quantized `2 / (3 * 1e-3)` headroom.
const MAX_INV_SIGMA_23_F32: f32 = TWO_THIRDS * 1.0e3 + 1.0;

/// Tank cubic soft-knee linear & cubic coefficients (`1.5` and `0.5`).
const LOOP_KNEE_THREE_HALVES: f32 = 1.5;
const LOOP_KNEE_HALF: f32 = 0.5;

/// Maximum runtime 1-pole HF damping pole inside the quad feedback matrix (`[0.0, 0.99995]`).
const TANK_MAX_DAMP_POLE_F32: f32 = 0.999_95;

/// Maximum bounded even-harmonic shimmer coefficient (`|eta_even| <= 0.5`).
pub const ETA_SHIMMER_MAX_F32: f32 = 0.5;
const TANK_MAX_ETA_EVEN_F32: f32 = ETA_SHIMMER_MAX_F32;

/// Compile-time `20 Hz` 1-pole LPF pole at `48 kHz` for zero-DC `eta_even` shimmer extraction
/// (`ref[repo.code.constant-eval-and-derivations]`).
pub const ETA_SHIMMER_LPF_POLE_48K: f32 = f32::from_bits(const_dc_blocker_pole_bits(20, 48_000));

/// Numeric safety ceiling for `g_inj`, `x_tank`, and feedback state vectors preventing `f32::MAX`
/// overflow to `±Inf` (`<= 2.0 * 1e22 << f32::MAX`) while preserving exact `±65,504.0` saturation.
const TANK_MAX_GINJ_ABS_F32: f32 = 1.0e4;
const TANK_MAX_INJECTED_ABS_F32: f32 = 1.0e18;
const TANK_MAX_STATE_ABS_F32: f32 = 1.0e24;

/// Wet & loop DC blocker minimum (`1e-4`) and maximum (`0.999995`, accommodating ZOH poles up to
/// `0.9999^0.125 = 0.9999875` at `384 kHz`).
const WET_DC_MIN_POLE_F32: f32 = 1.0e-4;
const WET_DC_MAX_POLE_F32: f32 = 0.999_995;

const _: () = assert!(MIN_SIGMA_SAT_F32 > 0.0 && MIN_SIGMA_SAT_F32 < TANK_MAX_SIGMA_SAT_F32);
const _: () =
    assert!(DEFAULT_INV_SIGMA_23_F32 > 0.6 && DEFAULT_INV_SIGMA_23_F32 < MAX_INV_SIGMA_23_F32);
const _: () = assert!(
    (DEFAULT_INV_SIGMA_23_F32 * 1.5 * TANK_MAX_SIGMA_SAT_F32 - 1.0) < 1.0e-6
        && (DEFAULT_INV_SIGMA_23_F32 * 1.5 * TANK_MAX_SIGMA_SAT_F32 - 1.0) > -1.0e-6
);
const _: () = assert!(ETA_SHIMMER_LPF_POLE_48K > 0.99 && ETA_SHIMMER_LPF_POLE_48K < 1.0);

#[inline(always)]
fn clamp_finite_range(x: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if x >= lo {
        if x <= hi { x } else { hi }
    } else if x < lo {
        lo
    } else {
        fallback
    }
}

/// Scrubs non-finite lanes (`NaN`/`±Inf`) and clamps magnitudes into `[-max_abs, max_abs]`.
#[inline(always)]
fn scrub_clamp_vec4<V: KernelVec4>(v: V, max_abs: f32) -> V {
    let limit = V::splat(max_abs);
    v.flush_recursive_state().clamp(limit.neg(), limit)
}

/// Shared cubic unity-slope saturator `gain_scale * v * (1.5 - 0.5 * v^2)` with
/// `v = clamp(x * norm_scale, -1, 1)` clamped within `[-clamp_ceil, clamp_ceil]`
/// (`ref[dsp.op-t.guard.bounded-history]`).
#[inline(always)]
fn cubic_soft_saturator_vec4<V: KernelVec4>(
    x: V,
    gain_scale: V,
    clamp_ceil: V,
    norm_scale: V,
) -> V {
    let v = x.mul(norm_scale).clamp(V::splat(-1.0), V::splat(1.0));
    let v2 = v.mul(v);
    let cubic = V::splat(LOOP_KNEE_THREE_HALVES)
        .fms(V::splat(LOOP_KNEE_HALF), v2)
        .mul(v);
    gain_scale.mul(cubic).clamp(clamp_ceil.neg(), clamp_ceil)
}

/// Applies the passive convex feedback matrix
/// `M_fb(alpha, beta) = alpha * H_4(1) + (1 - alpha) * (cos_beta * I_4 + sin_beta * J_2x2)`
/// satisfying `||M_fb(alpha, beta)||_2 <= 1.0` (`ref[dsp.op-t.loop.convex-shimmer-freeze]`).
#[inline(always)]
#[must_use]
pub fn apply_m_fb_vec4<V: KernelVec4>(
    r_givens: V,
    m_fb_alpha: f32,
    cos_beta: f32,
    sin_beta: f32,
) -> V {
    let alpha = clamp_finite_range(m_fb_alpha, 0.0, 1.0, 1.0);
    let half_sum = 0.5 * r_givens.horizontal_sum();
    let h4 = r_givens.sub(V::splat(half_sum));
    if alpha >= 1.0 {
        return h4;
    }
    let c = clamp_finite_range(cos_beta, -1.0, 1.0, 1.0);
    let s = clamp_finite_range(sin_beta, -1.0, 1.0, 0.0);
    let rot = r_givens
        .mul(V::splat(c))
        .fma(r_givens.pair_swap_neg(), V::splat(s));
    if alpha <= 0.0 {
        rot
    } else {
        V::splat(alpha).mul(h4).fma(V::splat(1.0 - alpha), rot)
    }
}

/// Cohesive 4-lane tank feedback parameters for [`step_op_t_feedback_vec4`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OpTFeedbackParams<V: KernelVec4> {
    /// Per-lane input injection weights (`g_inj`).
    pub g_inj: V,
    /// Pitch-down-protected effective bipolar loop gain clamped into
    /// `[-TANK_MAX_G_LIN_F32, +TANK_MAX_G_LIN_F32]`.
    pub g_loop_eff: f32,
    /// Unified loop saturator ceiling `sigma_sat` clamped into `[1e-3, TANK_MAX_SIGMA_SAT_F32]`.
    pub sigma_sat: f32,
    /// Cold-precomputed `2 / (3 * sigma_sat)` factor eliminating runtime `rcp_pos_nr2`.
    pub inv_sigma_23: f32,
    /// Continuous passive recirculation mix `mu_freeze` in `[0.0, 1.0]`.
    pub mu_freeze: f32,
    /// Cached Givens rotation cosine `cos(psi)`.
    pub cos_psi: f32,
    /// Cached Givens rotation sine `sin(psi)`.
    pub sin_psi: f32,
    /// Effective per-lane 1-pole HF damping pole (`[0.0, 0.99995]`, `0.0` bypasses damping).
    pub damp_pole_eff: f32,
    /// DF-I loop DC blocker pole (`[0.0, 0.999995]`, preserving ZOH poles at up to `384 kHz`).
    pub r_dc: f32,
    /// Convex `M_fb(alpha, beta)` Householder vs rotation blend in `[0.0, 1.0]` (`1.0` = `H_4(1)`).
    pub m_fb_alpha: f32,
    /// Precomputed `cos(beta)` for `M_fb(alpha, beta)` rotation term (`1.0` default).
    pub m_fb_cos_beta: f32,
    /// Precomputed `sin(beta)` for `M_fb(alpha, beta)` rotation term (`0.0` default).
    pub m_fb_sin_beta: f32,
    /// Zero-DC even-harmonic shimmer injection `eta_even` in `[-0.5, 0.5]`.
    pub eta_even: f32,
    /// ZOH-rescaled 1-pole LPF pole for shimmer DC removal (`ETA_SHIMMER_LPF_POLE_48K` at 48 kHz).
    pub eta_lpf_pole: f32,
    /// Post-sum feedback injection vector (`s_{sum,q}` = `alpha_sum_fb * sum_wet`).
    pub extra_inj: V,
    /// Unitary `H_4(1)` hold crossmix ratio `freeze_ortho_mix` in `[0.0, 1.0]`.
    pub freeze_ortho_mix: f32,
}

impl<V: KernelVec4> OpTFeedbackParams<V> {
    /// Constructs default v4-compatible parameters with `M_fb = H_4(1)` and zero shimmer/sum-fb.
    #[inline]
    #[must_use]
    pub fn defaults_with_r_dc(r_dc: f32) -> Self {
        Self {
            g_inj: V::zero(),
            g_loop_eff: 0.0,
            sigma_sat: TANK_MAX_SIGMA_SAT_F32,
            inv_sigma_23: DEFAULT_INV_SIGMA_23_F32,
            mu_freeze: 0.0,
            cos_psi: 1.0,
            sin_psi: 0.0,
            damp_pole_eff: 0.0,
            r_dc,
            m_fb_alpha: 1.0,
            m_fb_cos_beta: 1.0,
            m_fb_sin_beta: 0.0,
            eta_even: 0.0,
            eta_lpf_pole: ETA_SHIMMER_LPF_POLE_48K,
            extra_inj: V::zero(),
            freeze_ortho_mix: 0.0,
        }
    }
}

/// Persistent per-quad 4-lane feedback state updated by [`step_op_t_feedback_vec4`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OpTFeedbackState<V: KernelVec4> {
    /// Per-lane 1-pole HF damping state (`damp_state`).
    pub damp_state: V,
    /// Loop DF-I DC blocker previous input (`dc_x_prev`).
    pub dc_x_prev: V,
    /// Loop DF-I DC blocker previous output (`dc_y_prev`).
    pub dc_y_prev: V,
    /// Per-lane 1-pole LPF state for zero-DC `eta_even` shimmer (`eta_lpf_state`).
    pub eta_lpf_state: V,
}

/// Applies the tank unity-slope cubic saturator and bounded loop gain (`||G_loop|| < 1.0`,
/// `0 FDIV`, `ref[dsp.op-t.guard.bounded-history]`).
#[inline(always)]
#[must_use]
pub fn coercive_loop_limit_vec4<V: KernelVec4>(x: V, soft_limit: V, max_gain: V) -> V {
    let x_finite = V::select_le(x.abs(), V::splat(f32::MAX), x, V::zero());
    let g = max_gain.clamp(V::zero(), V::splat(MAX_LOOP_GAIN_F32));
    let sigma = soft_limit.clamp(
        V::splat(LOOP_LIMIT_MIN_SIGMA),
        V::splat(LOOP_LIMIT_MAX_SIGMA),
    );
    let inv_sigma = sigma.rcp_pos_nr3();
    let sat =
        cubic_soft_saturator_vec4(x_finite, sigma, sigma, V::splat(TWO_THIRDS).mul(inv_sigma));
    g.mul(sat).flush_subnormal()
}

/// Steps the orthogonal 4-lane `Op-T` transport tank feedback loop with zero `rcp`/`NR2` calls:
/// unified `sigma_sat` cubic saturator (`TANK_MAX_V_CEIL_F32`) -> pairwise 2×2 Givens
/// `R_block2(psi)` -> convex `M_fb(alpha, beta)` -> zero-DC `eta_even` shimmer + `g_inj * x_q` +
/// `extra_inj` -> 1-pole HF damping -> DF-I loop DC blocker -> continuous `mu_freeze` writeback
/// blend (`r_hold` via `freeze_ortho_mix`) -> `±65,504.0` clamp (`op_t_transport.md` §1.1.1).
#[inline(always)]
#[must_use]
pub fn step_op_t_feedback_vec4<V: KernelVec4>(
    v_read: V,
    r_win: V,
    x_tank_lr: (f32, f32),
    params: &OpTFeedbackParams<V>,
    state: &mut OpTFeedbackState<V>,
) -> V {
    let v_clean = v_read.flush_recursive_state();
    let r_win_clean = scrub_clamp_vec4(r_win, TANK_MAX_STATE_ABS_F32);
    let sigma_sat = clamp_finite_range(
        params.sigma_sat,
        MIN_SIGMA_SAT_F32,
        TANK_MAX_SIGMA_SAT_F32,
        TANK_MAX_SIGMA_SAT_F32,
    );
    let inv_sigma_23 = clamp_finite_range(
        params.inv_sigma_23,
        0.0,
        MAX_INV_SIGMA_23_F32,
        DEFAULT_INV_SIGMA_23_F32,
    );
    let g_eff = clamp_finite_range(
        params.g_loop_eff,
        -TANK_MAX_G_LIN_F32,
        TANK_MAX_G_LIN_F32,
        0.0,
    );
    let v_loop = cubic_soft_saturator_vec4(
        v_clean,
        V::splat(g_eff * sigma_sat),
        V::splat(TANK_MAX_V_CEIL_F32),
        V::splat(inv_sigma_23),
    );

    let rot_swap = v_loop.pair_swap_neg();
    let c = clamp_finite_range(params.cos_psi, -1.0, 1.0, 1.0);
    let s = clamp_finite_range(params.sin_psi, -1.0, 1.0, 0.0);
    let r_givens = v_loop.mul(V::splat(c)).fma(rot_swap, V::splat(s));

    let m_fb_out = apply_m_fb_vec4(
        r_givens,
        params.m_fb_alpha,
        params.m_fb_cos_beta,
        params.m_fb_sin_beta,
    );
    let eta = clamp_finite_range(
        params.eta_even,
        -TANK_MAX_ETA_EVEN_F32,
        TANK_MAX_ETA_EVEN_F32,
        0.0,
    );
    let fb_core = if eta == 0.0 {
        m_fb_out
    } else {
        let eta_pole = clamp_finite_range(
            params.eta_lpf_pole,
            0.0,
            WET_DC_MAX_POLE_F32,
            ETA_SHIMMER_LPF_POLE_48K,
        );
        let abs_v = v_loop.abs();
        let lpf_prev = scrub_clamp_vec4(state.eta_lpf_state, TANK_MAX_STATE_ABS_F32);
        let lpf_next = scrub_clamp_vec4(
            V::splat(1.0 - eta_pole)
                .mul(abs_v)
                .fma(V::splat(eta_pole), lpf_prev),
            TANK_MAX_STATE_ABS_F32,
        );
        state.eta_lpf_state = lpf_next;
        m_fb_out.fma(V::splat(eta), abs_v.sub(lpf_next))
    };

    let g_inj = scrub_clamp_vec4(params.g_inj, TANK_MAX_GINJ_ABS_F32);
    let x_quad = scrub_clamp_vec4(
        V::splat_pair(x_tank_lr.0, x_tank_lr.1),
        TANK_MAX_INJECTED_ABS_F32,
    );
    let extra_inj = scrub_clamp_vec4(params.extra_inj, TANK_MAX_INJECTED_ABS_F32);
    let v_fb = fb_core.fma(g_inj, x_quad).add(extra_inj);

    let p_damp = clamp_finite_range(params.damp_pole_eff, 0.0, TANK_MAX_DAMP_POLE_F32, 0.0);
    let damp_prev = scrub_clamp_vec4(state.damp_state, TANK_MAX_STATE_ABS_F32);
    let v_damp_raw = if p_damp == 0.0 {
        v_fb
    } else {
        V::splat(1.0 - p_damp)
            .mul(v_fb)
            .fma(V::splat(p_damp), damp_prev)
    };
    let v_damp = scrub_clamp_vec4(v_damp_raw, TANK_MAX_STATE_ABS_F32);
    state.damp_state = v_damp;

    let r_dc = clamp_finite_range(
        params.r_dc,
        0.0,
        WET_DC_MAX_POLE_F32,
        DC_BLOCKER_5HZ_48K_F32,
    );
    let alpha_dc = 0.5 * (1.0 + r_dc);
    let dc_x_prev = scrub_clamp_vec4(state.dc_x_prev, TANK_MAX_STATE_ABS_F32);
    let dc_y_prev = scrub_clamp_vec4(state.dc_y_prev, TANK_MAX_STATE_ABS_F32);
    let y_dc = scrub_clamp_vec4(
        V::splat(alpha_dc)
            .mul(v_damp.sub(dc_x_prev))
            .fma(V::splat(r_dc), dc_y_prev),
        TANK_MAX_STATE_ABS_F32,
    );
    state.dc_x_prev = v_damp;
    state.dc_y_prev = y_dc;

    let mu = clamp_finite_range(params.mu_freeze, 0.0, 1.0, 0.0);
    let w_ring = if mu == 0.0 {
        y_dc
    } else {
        let r_hold = compute_freeze_r_hold_vec4(r_win_clean, params.freeze_ortho_mix);
        V::splat(1.0 - mu).mul(y_dc).fma(V::splat(mu), r_hold)
    };
    scrub_clamp_vec4(w_ring, FP16_FINITE_MAX_F32).add(V::zero())
}

#[inline(always)]
fn step_wet_dc_channel(pole: f32, alpha: f32, px: &mut f32, py: &mut f32, input: f32) -> f32 {
    let x_clean = scrub_and_flush_f32_bits(input);
    let x_prev = scrub_and_flush_f32_bits(*px);
    let y_prev = scrub_and_flush_f32_bits(*py);
    let y = scrub_and_flush_f32_bits(alpha * (x_clean - x_prev) + pole * y_prev);
    *px = x_clean;
    *py = y;
    y
}

/// Applies the 2×2 stereo wet Givens rotation `(cos_psi, sin_psi)` and steps the non-recirculating
/// `5 Hz` stereo wet Direct-Form I DC blocker (`op_t_transport.md` §1.1.1).
#[inline(always)]
pub fn step_op_t_wet_dc_stereo_f32(
    y_raw_lr: (f32, f32),
    cos_psi: f32,
    sin_psi: f32,
    wet_dc_pole: f32,
    wet_dc_x: &mut [f32; 2],
    wet_dc_y: &mut [f32; 2],
) -> (f32, f32) {
    let yl_in = scrub_and_flush_f32_bits(y_raw_lr.0);
    let yr_in = scrub_and_flush_f32_bits(y_raw_lr.1);
    let c = if cos_psi.is_finite() { cos_psi } else { 1.0 };
    let s = if sin_psi.is_finite() { sin_psi } else { 0.0 };
    let y_wet_l = c * yl_in - s * yr_in;
    let y_wet_r = s * yl_in + c * yr_in;
    let p_wet = clamp_finite_range(
        wet_dc_pole,
        WET_DC_MIN_POLE_F32,
        WET_DC_MAX_POLE_F32,
        DC_BLOCKER_5HZ_48K_F32,
    );
    let alpha_wet = 0.5 * (1.0 + p_wet);
    let out_l = step_wet_dc_channel(
        p_wet,
        alpha_wet,
        &mut wet_dc_x[0],
        &mut wet_dc_y[0],
        y_wet_l,
    );
    let out_r = step_wet_dc_channel(
        p_wet,
        alpha_wet,
        &mut wet_dc_x[1],
        &mut wet_dc_y[1],
        y_wet_r,
    );
    (out_l, out_r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modal_and_transport::kautz::rotor_and_phasor::algebraic_unit_rotor_f32;
    use crate::simd::{GpuVec4, fp16_to_f32};
    use proptest::prelude::*;

    fn base_params(g_loop_eff: f32, sigma_sat: f32) -> OpTFeedbackParams<GpuVec4> {
        OpTFeedbackParams {
            g_loop_eff,
            sigma_sat,
            inv_sigma_23: 2.0 / (3.0 * sigma_sat),
            ..OpTFeedbackParams::defaults_with_r_dc(DC_BLOCKER_5HZ_48K_F32)
        }
    }

    /// verify[dsp.op-t.guard.bibo-decay]
    /// verify[dsp.tank.loop-saturator]
    /// verify[dsp.tank.quiet-feedback-knee]
    #[test]
    fn test_coercive_limiter_and_bipolar_g_loop_phase_inversion() {
        assert_eq!(fp16_to_f32(0x7BFF), FP16_FINITE_MAX_F32);
        let limited = coercive_loop_limit_vec4(
            GpuVec4::from_array([100.0, -100.0, 0.1, f32::NAN]),
            GpuVec4::from_array([0.8, 0.8, 0.8, 0.8]),
            GpuVec4::from_array([1.5, 0.9, 1.0, 0.5]),
        )
        .to_array();
        assert!((limited[0] - MAX_LOOP_GAIN_F32 * 0.8).abs() < 1.0e-5);
        assert!((limited[1] + 0.9 * 0.8).abs() < 1.0e-5);
        assert!(limited[2] > 0.095 && limited[2] < 0.1);
        assert_eq!(limited[3], 0.0);

        let v_in = GpuVec4::from_array([0.2, -0.3, 0.4, -0.1]);
        let mut st_pos = OpTFeedbackState::default();
        let mut st_neg = OpTFeedbackState::default();
        let y_pos = step_op_t_feedback_vec4(
            v_in,
            GpuVec4::zero(),
            (0.0, 0.0),
            &base_params(0.85, TANK_MAX_SIGMA_SAT_F32),
            &mut st_pos,
        )
        .to_array();
        let y_neg = step_op_t_feedback_vec4(
            v_in,
            GpuVec4::zero(),
            (0.0, 0.0),
            &base_params(-0.85, TANK_MAX_SIGMA_SAT_F32),
            &mut st_neg,
        )
        .to_array();
        for k in 0..4 {
            assert!((y_pos[k] + y_neg[k]).abs() < 1.0e-6);
        }
    }

    /// verify[dsp.op-t.ring.declaration]
    /// verify[dsp.op-t.guard.bounded-history]
    /// verify[dsp.op-t.guard.max-tree]
    /// verify[dsp.tank.captured-freeze]
    /// verify[dsp.tank.dc-blocker]
    /// verify[dsp.tank.feedback-loop]
    #[test]
    fn test_sigma_sat_mu_freeze_m_fb_shimmer_and_wet_dc() {
        for sigma in [TANK_MAX_SIGMA_SAT_F32, 0.25] {
            let g_eff = 0.85_f32;
            let p_lim = base_params(g_eff, sigma);
            let alpha_dc = 0.5 * (1.0 + p_lim.r_dc);
            let mut st_small = OpTFeedbackState::default();
            let y_small = step_op_t_feedback_vec4(
                GpuVec4::from_array([1.0e-3, -1.0e-3, 1.0e-3, -1.0e-3]),
                GpuVec4::zero(),
                (0.0, 0.0),
                &p_lim,
                &mut st_small,
            )
            .to_array();
            let slope = y_small[0] / (alpha_dc * 1.0e-3);
            assert!(
                (slope - g_eff).abs() < 1.0e-4,
                "sigma={sigma} slope={slope}"
            );

            let mut st_sat = OpTFeedbackState::default();
            let y_sat = step_op_t_feedback_vec4(
                GpuVec4::from_array([100.0, -100.0, 100.0, -100.0]),
                GpuVec4::zero(),
                (0.0, 0.0),
                &p_lim,
                &mut st_sat,
            )
            .to_array();
            let v_loop_sat = y_sat[0] / alpha_dc;
            assert!((v_loop_sat - g_eff * sigma).abs() < 1.0e-6);
            assert!(v_loop_sat <= TANK_MAX_V_CEIL_F32);
        }

        // Convex M_fb(0, beta) == SO(4) rotation preserves norm, eta_even has zero DC response.
        let r_g = GpuVec4::from_array([0.8, -0.3, 0.5, 0.1]);
        let (cb, sb) = algebraic_unit_rotor_f32(0.75);
        let m_rot = apply_m_fb_vec4(r_g, 0.0, cb, sb).to_array();
        let e_in: f64 = r_g
            .to_array()
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum();
        let e_rot: f64 = m_rot.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        assert!((e_rot - e_in).abs() < 1.0e-5);

        let mut st_shim = OpTFeedbackState::default();
        let p_shim = OpTFeedbackParams {
            eta_even: 0.45,
            ..base_params(0.8, 1.0)
        };
        let mut y_dc_shim = [0.0_f32; 4];
        for _ in 0..24_000 {
            y_dc_shim = step_op_t_feedback_vec4(
                GpuVec4::splat(0.5),
                GpuVec4::zero(),
                (0.0, 0.0),
                &p_shim,
                &mut st_shim,
            )
            .to_array();
        }
        for lane in y_dc_shim {
            assert!(lane.abs() < 1.0e-4, "shimmer DC residual={lane}");
        }

        // Feedback stability across 24,000 high-amplitude frames + DC blocking + freeze_mix blend.
        let params = OpTFeedbackParams {
            g_inj: GpuVec4::splat(0.5),
            cos_psi: 0.6,
            sin_psi: 0.8,
            ..base_params(TANK_MAX_G_LIN_F32, TANK_MAX_SIGMA_SAT_F32)
        };
        let mut fb_st = OpTFeedbackState::default();
        let mut acc = GpuVec4::zero();
        for _ in 0..24_000 {
            acc = step_op_t_feedback_vec4(acc, GpuVec4::zero(), (10.0, 10.0), &params, &mut fb_st);
            for lane in acc.to_array() {
                assert!(lane.is_finite() && lane.abs() <= FP16_FINITE_MAX_F32);
            }
        }
        for lane in acc.to_array() {
            assert!(lane.abs() < 1.0e-3, "DC blocker residual = {lane}");
        }
        for lane in fb_st.damp_state.to_array() {
            assert!((lane - 5.0).abs() < 1.0e-2, "damp_state = {lane}");
        }

        let r_win = GpuVec4::from_array([-0.5, 1.25, -4.0, 65_504.0]);
        let mut st_mu0 = OpTFeedbackState::default();
        let y0 = step_op_t_feedback_vec4(
            GpuVec4::from_array([0.2, -0.3, 0.4, -0.1]),
            GpuVec4::from_array([f32::MAX, f32::NAN, f32::INFINITY, -f32::MAX]),
            (0.3, -0.2),
            &params,
            &mut st_mu0,
        )
        .to_array();
        let mut st_mu1 = OpTFeedbackState::default();
        let y_mu1 = step_op_t_feedback_vec4(
            GpuVec4::from_array([0.2, -0.3, 0.4, -0.1]),
            r_win,
            (0.3, -0.2),
            &OpTFeedbackParams {
                mu_freeze: 1.5,
                ..params
            },
            &mut st_mu1,
        )
        .to_array();
        assert_eq!(y_mu1.map(f32::to_bits), r_win.to_array().map(f32::to_bits));

        let mut st_mu_mid = OpTFeedbackState::default();
        let y_mid = step_op_t_feedback_vec4(
            GpuVec4::from_array([0.2, -0.3, 0.4, -0.1]),
            r_win,
            (0.3, -0.2),
            &OpTFeedbackParams {
                mu_freeze: 0.25,
                ..params
            },
            &mut st_mu_mid,
        )
        .to_array();
        for (idx, lane) in y_mid.into_iter().enumerate() {
            let exp = 0.75 * y0[idx] + 0.25 * r_win.to_array()[idx];
            assert!((lane - exp).abs() < 1.0e-3);
        }

        // Wet DC rejects sustained constant offset cleanly.
        let (mut wx, mut wy) = ([0.0_f32; 2], [0.0_f32; 2]);
        let mut wet_out = (0.0, 0.0);
        for _ in 0..24_000 {
            wet_out = step_op_t_wet_dc_stereo_f32(
                (1.0, 0.0),
                0.0,
                1.0,
                DC_BLOCKER_5HZ_48K_F32,
                &mut wx,
                &mut wy,
            );
        }
        assert!(wet_out.0.abs() < 1.0e-5 && wet_out.1.abs() < 1.0e-5);
    }

    /// verify[dsp.tank.feedback-loop]
    /// verify[dsp.tank.loop-saturator]
    #[test]
    fn test_feedback_extreme_inputs_zero_gain_and_poison_recovery() {
        let extreme = GpuVec4::from_array([f32::MAX, -f32::MAX, 1.0e20, -1.0e20]);
        let params_hi = OpTFeedbackParams {
            sigma_sat: 2.0,
            r_dc: 0.999_987_5,
            ..base_params(TANK_MAX_G_LIN_F32, TANK_MAX_SIGMA_SAT_F32)
        };
        let mut st_hi = OpTFeedbackState::default();
        let out_hi =
            step_op_t_feedback_vec4(extreme, GpuVec4::zero(), (0.0, 0.0), &params_hi, &mut st_hi)
                .to_array();
        let exp_abs = (TANK_MAX_G_LIN_F32 * TANK_MAX_SIGMA_SAT_F32) * (0.5 * (1.0 + 0.999_987_5));
        for (idx, exp) in [exp_abs, -exp_abs, exp_abs, -exp_abs]
            .into_iter()
            .enumerate()
        {
            assert!((out_hi[idx] - exp).abs() < 1.0e-6);
        }

        let params_zero = OpTFeedbackParams {
            g_loop_eff: 0.0,
            damp_pole_eff: 0.5,
            ..params_hi
        };
        let mut st_zero = OpTFeedbackState::default();
        let out_zero = step_op_t_feedback_vec4(
            extreme,
            GpuVec4::from_array([f32::NAN, f32::MAX, -f32::INFINITY, -0.0]),
            (0.0, 0.0),
            &params_zero,
            &mut st_zero,
        )
        .to_array();
        assert_eq!(out_zero.map(f32::to_bits), [0; 4]);

        let mut st_poison = OpTFeedbackState {
            damp_state: GpuVec4::from_array([f32::NAN, f32::INFINITY, f32::MAX, -f32::MAX]),
            dc_x_prev: GpuVec4::from_array([f32::NAN, f32::NEG_INFINITY, f32::MAX, -f32::MAX]),
            dc_y_prev: GpuVec4::from_array([f32::NAN, f32::INFINITY, -f32::MAX, f32::MAX]),
            eta_lpf_state: GpuVec4::from_array([f32::NAN, f32::INFINITY, f32::MAX, -f32::MAX]),
        };
        let params_poison = OpTFeedbackParams {
            g_inj: GpuVec4::from_array([f32::INFINITY, f32::NAN, 1.0, -1.0]),
            sigma_sat: f32::NAN,
            inv_sigma_23: f32::NAN,
            mu_freeze: f32::NEG_INFINITY,
            damp_pole_eff: 0.5,
            eta_even: 0.5,
            eta_lpf_pole: f32::NAN,
            extra_inj: GpuVec4::from_array([f32::NAN, f32::INFINITY, 1.0, -1.0]),
            freeze_ortho_mix: f32::NAN,
            ..params_hi
        };
        let out_poison = step_op_t_feedback_vec4(
            GpuVec4::splat(0.5),
            GpuVec4::splat(f32::NAN),
            (1.0, -1.0),
            &params_poison,
            &mut st_poison,
        )
        .to_array();
        for lane in out_poison {
            assert!(lane.is_finite() && lane.abs() <= FP16_FINITE_MAX_F32);
        }
    }

    proptest! {
        #[test]
        fn prop_coercive_loop_limit_is_strictly_passive_and_bounded(
            x in prop::array::uniform4(-100.0_f32..100.0_f32),
            soft_limit in 0.01_f32..4.0_f32,
            max_gain in 0.0_f32..2.0_f32,
        ) {
            let out = coercive_loop_limit_vec4(
                GpuVec4::from_array(x),
                GpuVec4::splat(soft_limit),
                GpuVec4::splat(max_gain),
            )
            .to_array();
            let eff_gain = max_gain.clamp(0.0, MAX_LOOP_GAIN_F32);
            for lane in 0..4 {
                prop_assert!(out[lane].is_finite());
                prop_assert!(out[lane].abs() <= eff_gain * soft_limit + 1.0e-5);
                prop_assert!(out[lane].abs() <= x[lane].abs() + 1.0e-6);
            }
        }

        #[test]
        fn prop_m_fb_norm_is_strictly_bounded_by_one(
            v in prop::array::uniform4(-8.0_f32..8.0_f32),
            alpha in 0.0_f32..=1.0_f32,
            beta in -core::f32::consts::PI..=core::f32::consts::PI,
        ) {
            let (cb, sb) = algebraic_unit_rotor_f32(beta);
            let out = apply_m_fb_vec4(GpuVec4::from_array(v), alpha, cb, sb).to_array();
            let e_in: f64 = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
            let e_out: f64 = out.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
            prop_assert!(e_out <= e_in + 1.0e-4 * e_in.max(1.0));
        }

        #[test]
        fn prop_feedback_bipolar_and_mu_freeze_remain_bounded_and_convex(
            v_read in prop::array::uniform4(-16.0_f32..16.0_f32),
            r_win in prop::array::uniform4(-16.0_f32..16.0_f32),
            x_l in -4.0_f32..4.0_f32,
            x_r in -4.0_f32..4.0_f32,
            sigma_sat in 1.0e-3_f32..TANK_MAX_SIGMA_SAT_F32,
            g_loop in -1.5_f32..1.5_f32,
            mu_freeze in 0.0_f32..1.0_f32,
            m_fb_alpha in 0.0_f32..=1.0_f32,
        ) {
            let params0 = OpTFeedbackParams {
                g_inj: GpuVec4::splat(0.5),
                damp_pole_eff: 0.25,
                m_fb_alpha,
                ..base_params(g_loop, sigma_sat)
            };
            let mut st0 = OpTFeedbackState::default();
            let mut stm = OpTFeedbackState::default();
            let y0 = step_op_t_feedback_vec4(
                GpuVec4::from_array(v_read),
                GpuVec4::from_array(r_win),
                (x_l, x_r),
                &params0,
                &mut st0,
            )
            .to_array();
            let ym = step_op_t_feedback_vec4(
                GpuVec4::from_array(v_read),
                GpuVec4::from_array(r_win),
                (x_l, x_r),
                &OpTFeedbackParams { mu_freeze, ..params0 },
                &mut stm,
            )
            .to_array();
            for lane in 0..4 {
                prop_assert!(ym[lane].is_finite() && ym[lane].abs() <= FP16_FINITE_MAX_F32);
                let exp = (1.0 - mu_freeze) * y0[lane] + mu_freeze * r_win[lane];
                prop_assert!((ym[lane] - exp).abs() < 1.0e-4);
            }
        }
    }
}
