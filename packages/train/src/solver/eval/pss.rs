//! Analytical Periodic Steady-State (`PSS`) boundary jump and exact Implicit-Function-Theorem
//! (`IFT`) wrap-around BPTT adjoint for settled exact integer-period Regime-1 multisine slices
//! (`N = k * N_p`; `ADR-0030`, `ref[train.pipeline.backbone-trajectory-opt]`).
//!
//! - **Periodicity Guard:** Activates strictly when `N = k * N_p` (`N_p >= 64`), the input
//!   waveform is `N_p`-periodic across periods, no incommensurate free-running `PooledBusP`
//!   phasor (`phasor_freq_hz`) or sub-octave tracker breaks `N_p`-periodicity, and no `Pooled Q`
//!   quantizer/ZOH or `TransportQuad` is active; otherwise falls back cleanly to warm-carry /
//!   standard evaluation.
//! - **Linear States (`TPT-SVF`, `H1` Hilbert allpass, 1-pole `D_0` / `T_refl` / `T1`):**
//!   Exact closed-form jump $\mathbf{x}_{\mathrm{PSS}}[0] = (\mathbf{I} - \mathbf{M})^{-1}\mathbf{x}_0[N_p]$
//!   paired with $\bar{\mathbf{x}}_{\mathrm{wrap}} = (\mathbf{I} - \mathbf{M}^\top)^{-1}\bar{\mathbf{x}}[0]$.
//! - **Nonlinear Monotone Contractions (Asymmetric `ParaLRU` on `[0, 2*eps]` & Demagnetized
//!   `Play-ADAA1`):** Safeguarded scalar Newton–Steffensen fixed-point jumps (`< 1e-12` residual
//!   even at $\tau_{\mathrm{rel}} = 10\text{ s}$) paired with exact IFT wrap-around BPTT
//!   $\bar{x}_{\mathrm{wrap}} = (1 - \Phi')^{-1}\bar{x}[0]$.

mod model_pss;
mod strip_pss;

pub use model_pss::{
    compute_v5_model_pss_initial_state, eval_v5_model_pss_bptt, eval_v5_model_pss_forward,
};
pub use strip_pss::{
    StripPssForwardOutput, StripPssTape, eval_strip_pss_bptt_f64, eval_strip_pss_forward_f64,
};

use crate::solver::model::SonaV5ModelF64;
use crate::solver::pooled::op_t_quad::is_op_t_quad_active;

use super::SonaV5EvalConfig;
use super::chunked::ResolvedEvalPlan;
use super::strip_bptt::cell_math::soft_rect_quartic_f64;

/// Minimum host-frame period length accepted by the analytical `PSS` periodicity guard.
pub const PSS_MIN_PERIOD_FRAMES: usize = 64;

/// Relative tolerance for checking input waveform periodicity across `k >= 2` periods.
const PSS_WAVEFORM_PERIODIC_REL_TOL: f64 = 1.0e-10;

/// Integer-cycle tolerance for verifying `PooledBusP` phasor commensurability over `N_p` frames.
const PSS_PHASOR_COMMENSURATE_TOL: f64 = 1.0e-9;

/// Relative fixed-point convergence target for scalar Newton–Steffensen `PSS` jumps.
const PSS_SCALAR_FIXED_POINT_TOL: f64 = 1.0e-14;

/// Maximum safeguarded Newton–Steffensen iterations for scalar monotone contractions.
const PSS_MAX_NEWTON_ITERS: usize = 12;

const _: () = assert!(PSS_MIN_PERIOD_FRAMES >= 64);
const _: () = assert!(PSS_MAX_NEWTON_ITERS >= 4 && PSS_MAX_NEWTON_ITERS <= 16);

/// Explicit reason why the analytical `PSS` periodicity guard rejected a slice and fell back to
/// warm-carry / standard evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PssFallbackReason {
    /// Requested `period_frames` is smaller than [`PSS_MIN_PERIOD_FRAMES`].
    PeriodTooShort,
    /// Input length `N` is zero, shorter than `N_p`, or not an exact integer multiple `k * N_p`.
    NonIntegerPeriodMultiple,
    /// Multi-period (`k >= 2`) input waveform is aperiodic across period boundaries (e.g. `R2..R4`).
    AperiodicInputWaveform,
    /// Active `PooledBusP` quadrature phasor (`phasor_freq_hz`) is incommensurate with `N_p`.
    IncommensuratePooledPPhasor,
    /// Active `T1+` sub-octave tracker (`op_p_alpha_oct` / `op_p_beta_oc2`) breaks `N_p`-periodicity.
    ActiveSubOctaveTracker,
    /// Active `Pooled Q` (clocked ZOH or staircase bitcrusher) requires standard evaluation.
    ActiveClockedPooledQ,
    /// Active `Op-T` `TransportQuad` requires warm-carry / standard stateful rollout.
    ActiveTransportQuad,
}

/// Outcome of [`check_pss_periodicity_guard`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PssEligibility {
    /// Slice and model satisfy exact `N_p`-periodicity for analytical `PSS` and IFT wrap-around BPTT.
    Eligible {
        /// Exact period length `N_p` in host `1x` frames.
        period_frames: usize,
        /// Exact positive integer period count `k = N / N_p`.
        num_periods: usize,
    },
    /// Slice or model breaks `N_p`-periodicity; caller falls back to warm-carry / standard eval.
    Ineligible(PssFallbackReason),
}

impl PssEligibility {
    /// Returns `Some((period_frames, num_periods))` when eligible, else `None`.
    #[inline]
    #[must_use]
    pub const fn eligible_periods(self) -> Option<(usize, usize)> {
        match self {
            Self::Eligible {
                period_frames,
                num_periods,
            } => Some((period_frames, num_periods)),
            Self::Ineligible(_) => None,
        }
    }

    /// Returns `true` when analytical `PSS` is permitted.
    #[inline]
    #[must_use]
    pub const fn is_eligible(self) -> bool {
        matches!(self, Self::Eligible { .. })
    }
}

/// Scalar periodic fixed-point solution produced by Newton–Steffensen orbit iteration.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PssScalarFixedPoint {
    /// Periodic steady-state initial condition $x_{\mathrm{PSS}}[0]$ satisfying $\Phi(x_0) = x_0$.
    pub state_0: f64,
    /// Exact 1-period Poincaré map derivative $\Phi'(x_{\mathrm{PSS}}[0]) \in [0, 1)$.
    pub phi_prime: f64,
    /// Final absolute fixed-point residual $|\Phi(x_0) - x_0|$.
    pub residual: f64,
    /// Number of Newton–Steffensen fixed-point evaluations executed.
    pub iterations: usize,
}

/// Evaluates the analytical `PSS` periodicity guard for `model`, stereo inputs `(in_l, in_r)`,
/// `cfg`, and candidate period length `period_frames`.
#[must_use]
pub fn check_pss_periodicity_guard(
    model: &SonaV5ModelF64,
    in_l: &[f64],
    in_r: &[f64],
    cfg: &SonaV5EvalConfig,
    period_frames: usize,
) -> PssEligibility {
    if period_frames < PSS_MIN_PERIOD_FRAMES {
        return PssEligibility::Ineligible(PssFallbackReason::PeriodTooShort);
    }
    let n = in_l.len();
    if n != in_r.len() || n < period_frames || !n.is_multiple_of(period_frames) {
        return PssEligibility::Ineligible(PssFallbackReason::NonIntegerPeriodMultiple);
    }
    let num_periods = n / period_frames;
    if num_periods > 1 && !inputs_are_periodic(in_l, in_r, period_frames) {
        return PssEligibility::Ineligible(PssFallbackReason::AperiodicInputWaveform);
    }

    let sr = cfg.sample_rate_hz.max(44_100.0);
    let plan = ResolvedEvalPlan::build(model, cfg, in_l, in_r);

    for q in 0..plan.active_quads {
        if is_op_t_quad_active(&model.transport_quads[q]) {
            return PssEligibility::Ineligible(PssFallbackReason::ActiveTransportQuad);
        }
    }
    if plan.q_pre_mix > 0.0 || plan.q_post_mix > 0.0 {
        return PssEligibility::Ineligible(PssFallbackReason::ActiveClockedPooledQ);
    }
    if plan.p_params.active {
        if plan.p_params.t1_params.alpha_oct > 0.0 || plan.p_params.t1_params.beta_oc2 > 0.0 {
            return PssEligibility::Ineligible(PssFallbackReason::ActiveSubOctaveTracker);
        }
        let period_sec = (period_frames as f64) / sr;
        for &f_hz in &model.pooled_p.phasor_freq_hz {
            if f_hz.is_finite() && f_hz.abs() > 0.0 {
                let cycles = f_hz * period_sec;
                if (cycles - cycles.round()).abs() > PSS_PHASOR_COMMENSURATE_TOL {
                    return PssEligibility::Ineligible(
                        PssFallbackReason::IncommensuratePooledPPhasor,
                    );
                }
            }
        }
    }

    PssEligibility::Eligible {
        period_frames,
        num_periods,
    }
}

/// Checks whether `(in_l, in_r)` repeat with exact period `period_frames` within relative
/// tolerance `1e-10`.
#[must_use]
pub(crate) fn inputs_are_periodic(in_l: &[f64], in_r: &[f64], period_frames: usize) -> bool {
    let n = in_l.len().min(in_r.len());
    if period_frames == 0 || n < period_frames || !n.is_multiple_of(period_frames) {
        return false;
    }
    if n == period_frames {
        return true;
    }
    let mut peak = 0.0_f64;
    for t in 0..period_frames {
        peak = peak.max(in_l[t].abs()).max(in_r[t].abs());
    }
    let tol = PSS_WAVEFORM_PERIODIC_REL_TOL * peak.max(1.0e-12);
    for t in period_frames..n {
        let base = t % period_frames;
        if (in_l[t] - in_l[base]).abs() > tol || (in_r[t] - in_r[base]).abs() > tol {
            return false;
        }
    }
    true
}

/// Multiplies two `2 x 2` row-major matrices `a * b`.
#[inline]
#[must_use]
pub const fn mat2_mul(a: [[f64; 2]; 2], b: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}

/// Raises a `2 x 2` row-major matrix `base` to integer power `exp` in $O(\log \mathrm{exp})$.
#[inline]
#[must_use]
pub fn mat2_pow(mut base: [[f64; 2]; 2], mut exp: usize) -> [[f64; 2]; 2] {
    let mut acc = [[1.0, 0.0], [0.0, 1.0]];
    while exp > 0 {
        if (exp & 1) != 0 {
            acc = mat2_mul(acc, base);
        }
        exp >>= 1;
        if exp > 0 {
            base = mat2_mul(base, base);
        }
    }
    acc
}

/// Solves $\mathbf{x}_{\mathrm{PSS}}[0] = (\mathbf{I}_2 - \mathbf{M})^{-1} \mathbf{x}_0[N_p]$
/// for a strictly contractive `2 x 2` monodromy matrix $\mathbf{M}$.
#[inline]
#[must_use]
pub fn solve_linear_2x2_pss(monodromy: [[f64; 2]; 2], x0_end: [f64; 2]) -> [f64; 2] {
    let a = 1.0 - monodromy[0][0];
    let b = -monodromy[0][1];
    let c = -monodromy[1][0];
    let d = 1.0 - monodromy[1][1];
    let det = a * d - b * c;
    if !det.is_finite() || det.abs() <= 1.0e-15 {
        return x0_end;
    }
    let inv = 1.0 / det;
    [
        (d * x0_end[0] - b * x0_end[1]) * inv,
        (-c * x0_end[0] + a * x0_end[1]) * inv,
    ]
}

/// Solves the IFT wrap-around adjoint $\bar{\mathbf{x}}_{\mathrm{wrap}} =
/// (\mathbf{I}_2 - \mathbf{M}^\top)^{-1} \bar{\mathbf{x}}[0]$ for a `2 x 2` monodromy $\mathbf{M}$.
#[inline]
#[must_use]
pub fn solve_linear_2x2_ift_wrap(monodromy: [[f64; 2]; 2], x_bar_0: [f64; 2]) -> [f64; 2] {
    let mt = [
        [monodromy[0][0], monodromy[1][0]],
        [monodromy[0][1], monodromy[1][1]],
    ];
    solve_linear_2x2_pss(mt, x_bar_0)
}

/// Solves scalar 1-pole `PSS` boundary state $x_{\mathrm{PSS}}[0] = x_0[N_p] / (1 - p^{N_p})$.
#[inline]
#[must_use]
pub fn solve_linear_1pole_pss(pole: f64, period: usize, x0_end: f64) -> f64 {
    if pole <= 0.0 || period == 0 {
        return x0_end;
    }
    let p_pow = pole.powi(period.min(i32::MAX as usize) as i32);
    let denom = 1.0 - p_pow;
    if denom.abs() <= 1.0e-15 {
        x0_end
    } else {
        x0_end / denom
    }
}

/// Solves scalar 1-pole IFT wrap-around adjoint $\bar{x}_{\mathrm{wrap}} = \bar{x}[0] / (1 - p^{N_p})$.
#[inline]
#[must_use]
pub fn solve_linear_1pole_ift_wrap(pole: f64, period: usize, x_bar_0: f64) -> f64 {
    solve_linear_1pole_pss(pole, period, x_bar_0)
}

/// Evaluates the compensated period increment `de = Phi(e0) - e0` and exact derivative
/// `j = Phi'(e0)` without catastrophic cancellation even when `tau_rel = 10 s` and `1 - Phi' ~ 1e-4`.
#[inline]
fn eval_asym_paralru_period_increment(
    drive: &[f64],
    e0: f64,
    alpha: f64,
    delta_alpha: f64,
    rail: f64,
) -> (f64, f64) {
    let one_m_a = 1.0 - alpha;
    let mut de = 0.0_f64;
    let mut j_prod = 1.0_f64;
    if delta_alpha <= 0.0 {
        for &d in drive {
            let e_cur = e0 + de;
            let step = one_m_a * (d - e_cur);
            let e_raw = e_cur + step;
            if e_raw.abs() < rail {
                de += step;
                j_prod *= alpha;
            } else {
                de = e_raw.clamp(-rail, rail) - e0;
                j_prod = 0.0;
            }
        }
        return (de, j_prod);
    }
    for &d in drive {
        let e_cur = e0 + de;
        let diff = d - e_cur;
        let (phi, dphi) = soft_rect_quartic_f64(diff);
        let step = one_m_a * diff + delta_alpha * phi;
        let e_raw = e_cur + step;
        if e_raw.abs() < rail {
            de += step;
            j_prod *= alpha - delta_alpha * dphi;
        } else {
            de = e_raw.clamp(-rail, rail) - e0;
            j_prod = 0.0;
        }
    }
    (de, j_prod)
}

/// Solves the exact periodic steady-state initial envelope $e_{\mathrm{PSS}}[0] = \Phi(e_{\mathrm{PSS}}[0])$
/// for an asymmetric `ParaLRU` lane using `[0, 2*eps]` quartic soft-rectifier support via
/// safeguarded scalar Newton–Steffensen fixed-point jumps (`< 1e-12` residual even at
/// $\tau_{\mathrm{rel}} = 10\text{ s}$).
#[must_use]
pub fn solve_asym_paralru_pss_orbit(
    drive: &[f64],
    alpha: f64,
    delta_alpha: f64,
    rail: f64,
) -> PssScalarFixedPoint {
    if drive.is_empty() || alpha <= 0.0 {
        return PssScalarFixedPoint {
            state_0: 0.0,
            phi_prime: 0.0,
            residual: 0.0,
            iterations: 0,
        };
    }

    let mut d_min = f64::INFINITY;
    let mut d_max = f64::NEG_INFINITY;
    let mut d_sum = 0.0_f64;
    for &d in drive {
        d_min = d_min.min(d);
        d_max = d_max.max(d);
        d_sum += d;
    }
    let d_mean = d_sum / (drive.len() as f64);
    let mut lo = d_min.clamp(-rail, rail);
    let mut hi = d_max.clamp(-rail, rail);

    // Physics-informed starting point: exact mean for symmetric linear 1-pole (`1` jump),
    // and attack/release-ratio weighted quantile estimate for asymmetric peak-hold (`2..3` jumps).
    let mut e = if delta_alpha <= 0.0 {
        d_mean.clamp(lo, hi)
    } else {
        let ratio = (delta_alpha / (1.0 - alpha).max(1.0e-12)).sqrt() * 0.16;
        let w = ratio / (ratio + 1.0);
        (d_mean + w * (d_max - d_mean)).clamp(lo, hi)
    };
    let mut last_j = 0.0_f64;
    let mut last_res = f64::INFINITY;

    for iter in 1..=PSS_MAX_NEWTON_ITERS {
        let (f_val, j_val) = eval_asym_paralru_period_increment(drive, e, alpha, delta_alpha, rail);
        let res = f_val.abs();
        let denom = (1.0 - j_val).max(1.0e-15);
        let est_state_err = res / denom;
        last_j = j_val;
        last_res = res;

        let scale = 1.0 + e.abs();
        if res <= PSS_SCALAR_FIXED_POINT_TOL * scale && est_state_err <= 1.0e-13 * scale {
            return PssScalarFixedPoint {
                state_0: e,
                phi_prime: j_val,
                residual: res,
                iterations: iter,
            };
        }
        if f_val > 0.0 {
            lo = lo.max(e);
        } else {
            hi = hi.min(e);
        }
        let newton_cand = (e + f_val / denom).clamp(-rail, rail);
        e = if newton_cand > lo && newton_cand < hi {
            newton_cand
        } else {
            0.5 * (lo + hi)
        };
        if (hi - lo) <= 1.0e-14 * scale {
            let (ff, jf) = eval_asym_paralru_period_increment(drive, e, alpha, delta_alpha, rail);
            return PssScalarFixedPoint {
                state_0: e,
                phi_prime: jf,
                residual: ff.abs(),
                iterations: iter + 1,
            };
        }
    }

    PssScalarFixedPoint {
        state_0: e,
        phi_prime: last_j,
        residual: last_res,
        iterations: PSS_MAX_NEWTON_ITERS,
    }
}

#[inline]
fn eval_play_adaa1_period_map(
    r_raw: &[f64],
    p0: f64,
    alpha_demag: f64,
    hyst_rho: f64,
) -> (f64, f64) {
    let mut p = p0;
    let mut j_prod = 1.0_f64;
    for &r in r_raw {
        let diff = r - alpha_demag * p;
        if diff.abs() < hyst_rho {
            p *= alpha_demag;
            j_prod *= alpha_demag;
        } else {
            p = r - diff.clamp(-hyst_rho, hyst_rho);
            j_prod = 0.0;
        }
    }
    (p, j_prod)
}

/// Solves the exact periodic steady-state initial play state $p_{\mathrm{PSS}}[0] = \Phi_p(p_{\mathrm{PSS}}[0])$
/// for a demagnetized `Play-ADAA1` lane via safeguarded scalar Newton–Steffensen jumps.
#[must_use]
pub fn solve_play_adaa1_pss_orbit(
    r_raw: &[f64],
    alpha_demag: f64,
    hyst_rho: f64,
) -> PssScalarFixedPoint {
    if r_raw.is_empty() || hyst_rho <= 0.0 {
        return PssScalarFixedPoint {
            state_0: 0.0,
            phi_prime: 0.0,
            residual: 0.0,
            iterations: 0,
        };
    }

    let mut p = 0.0_f64;
    let mut bound = 0.0_f64;
    for &r in r_raw {
        bound = bound.max(r.abs());
    }
    let mut lo = -bound;
    let mut hi = bound;
    let mut last_j = 0.0_f64;
    let mut last_res = f64::INFINITY;

    for iter in 1..=PSS_MAX_NEWTON_ITERS {
        let (p_end, j_val) = eval_play_adaa1_period_map(r_raw, p, alpha_demag, hyst_rho);
        let f_val = p_end - p;
        let res = f_val.abs();
        last_j = j_val;
        last_res = res;

        let tol = PSS_SCALAR_FIXED_POINT_TOL * (1.0 + p.abs() + p_end.abs());
        if res <= tol {
            return PssScalarFixedPoint {
                state_0: p,
                phi_prime: j_val,
                residual: res,
                iterations: iter,
            };
        }
        if f_val > 0.0 {
            lo = lo.max(p);
        } else {
            hi = hi.min(p);
        }
        let denom = (1.0 - j_val).max(1.0e-15);
        let cand = (p + f_val / denom).clamp(-bound, bound);
        p = if cand > lo && cand < hi {
            cand
        } else {
            0.5 * (lo + hi)
        };
    }

    PssScalarFixedPoint {
        state_0: p,
        phi_prime: last_j,
        residual: last_res,
        iterations: PSS_MAX_NEWTON_ITERS,
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_kernels::DYN_D_SAFETY_RAIL;
    use dnam_vm::Tier;

    use crate::solver::eval::strip_bptt::{demag_alpha_f64, hydrate_d_asym_poles_and_derivs};
    use crate::solver::model::SonaV5ModelF64;

    use super::*;

    #[test]
    fn test_asym_paralru_10s_release_and_play_adaa1_newton_steffensen_fixed_point() {
        let fs_core = 96_000.0;
        let mp = 32_768_usize; // 16,384 host frames @ 2x
        let drive: Vec<f64> = (0..mp)
            .map(|m| {
                let ph = TAU * (m as f64) / (mp as f64);
                let x = 0.45 * (3.0 * ph).sin()
                    + 0.30 * (11.0 * ph + 0.7).cos()
                    + 0.22 * (29.0 * ph - 0.4).sin();
                0.85 * x.abs()
            })
            .collect();
        // Extreme 10 ms attack / 10 s release asymmetric ParaLRU (29.3 periods = 1 tau_rel!).
        let poles = hydrate_d_asym_poles_and_derivs(100.0, 0.1, fs_core);
        let fp = solve_asym_paralru_pss_orbit(
            &drive,
            poles.alpha,
            poles.delta_alpha,
            f64::from(DYN_D_SAFETY_RAIL),
        );
        assert!(
            fp.residual < 1.0e-12,
            "10 s asymmetric ParaLRU residual={:.3e} iters={}",
            fp.residual,
            fp.iterations
        );
        assert!(
            fp.iterations <= 5,
            "expected fast Newton convergence, got {}",
            fp.iterations
        );
        assert!(fp.phi_prime >= 0.0 && fp.phi_prime < 1.0);

        // Compare against explicit multi-period rollout (80 periods = 27.3 s).
        let mut e_roll = fp.state_0;
        let (de_after, _) = eval_asym_paralru_period_increment(
            &drive,
            e_roll,
            poles.alpha,
            poles.delta_alpha,
            f64::from(DYN_D_SAFETY_RAIL),
        );
        assert!(de_after.abs() < 1.0e-12);
        e_roll = 0.0;
        for _ in 0..80 {
            let (de, _) = eval_asym_paralru_period_increment(
                &drive,
                e_roll,
                poles.alpha,
                poles.delta_alpha,
                f64::from(DYN_D_SAFETY_RAIL),
            );
            e_roll += de;
        }
        assert!(
            (fp.state_0 - e_roll).abs() < 1.0e-5,
            "PSS={:.9} vs 80-period rollout={:.9}",
            fp.state_0,
            e_roll
        );

        // Symmetric linear 1-pole exact convergence in 1 Newton jump.
        let poles_sym = hydrate_d_asym_poles_and_derivs(0.0, 0.1, fs_core);
        let fp_sym = solve_asym_paralru_pss_orbit(
            &drive,
            poles_sym.alpha,
            poles_sym.delta_alpha,
            f64::from(DYN_D_SAFETY_RAIL),
        );
        assert!(fp_sym.residual < 1.0e-12);
        assert!(fp_sym.iterations <= 2);

        // Play-ADAA1 fixed point on periodic odd-random signal.
        let r_raw: Vec<f64> = (0..2_048)
            .map(|m| {
                let ph = TAU * (m as f64) / 2_048.0;
                1.8 * (ph).sin() + 0.65 * (5.0 * ph + 0.3).cos()
            })
            .collect();
        let fp_play = solve_play_adaa1_pss_orbit(&r_raw, demag_alpha_f64(fs_core), 0.35);
        assert!(
            fp_play.residual < 1.0e-12,
            "Play-ADAA1 residual={:.3e} iters={}",
            fp_play.residual,
            fp_play.iterations
        );
        assert!(fp_play.iterations <= 3);
    }

    #[test]
    fn test_pss_periodicity_guard_checks_period_waveform_lfo_and_quads() {
        let sr = 48_000.0;
        let np = 256_usize;
        let sig: Vec<f64> = (0..np)
            .map(|t| 0.4 * (TAU * 3.0 * (t as f64) / (np as f64)).sin())
            .collect();
        let mut two_per = sig.clone();
        two_per.extend_from_slice(&sig);

        let mut model = SonaV5ModelF64::new(sr);
        let cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        assert_eq!(
            check_pss_periodicity_guard(&model, &two_per, &two_per, &cfg, np),
            PssEligibility::Eligible {
                period_frames: np,
                num_periods: 2,
            }
        );
        assert_eq!(
            check_pss_periodicity_guard(&model, &sig, &sig, &cfg, 32),
            PssEligibility::Ineligible(PssFallbackReason::PeriodTooShort)
        );
        assert_eq!(
            check_pss_periodicity_guard(&model, &sig[..200], &sig[..200], &cfg, np),
            PssEligibility::Ineligible(PssFallbackReason::NonIntegerPeriodMultiple)
        );

        let mut aperiodic = two_per.clone();
        aperiodic[np + 10] += 0.25;
        assert_eq!(
            check_pss_periodicity_guard(&model, &aperiodic, &aperiodic, &cfg, np),
            PssEligibility::Ineligible(PssFallbackReason::AperiodicInputWaveform)
        );

        // Incommensurate PooledBusP SSM-LFO rejects PSS cleanly.
        model.pooled_p.crossbar_op_gains[0] = 0.5;
        model.pooled_p.phasor_freq_hz[0] = 3.7; // 3.7 * 256 / 48000 = 0.01973 cycles (incommensurate!)
        assert_eq!(
            check_pss_periodicity_guard(&model, &sig, &sig, &cfg, np),
            PssEligibility::Ineligible(PssFallbackReason::IncommensuratePooledPPhasor)
        );
        // Exact integer-cycle phasor frequency (187.5 Hz -> 1.0 cycle per 256 samples @ 48k) is eligible!
        model.pooled_p.phasor_freq_hz[0] = sr / (np as f64);
        assert!(check_pss_periodicity_guard(&model, &sig, &sig, &cfg, np).is_eligible());

        // Active sub-octave tracker rejects PSS.
        model.pooled_p.op_p_alpha_oct = 0.5;
        assert_eq!(
            check_pss_periodicity_guard(&model, &sig, &sig, &cfg, np),
            PssEligibility::Ineligible(PssFallbackReason::ActiveSubOctaveTracker)
        );
        model.pooled_p.op_p_alpha_oct = 0.0;
        model.pooled_p.crossbar_op_gains[0] = 0.0;
        model.pooled_p.phasor_freq_hz = [0.0; 4];

        // Active clocked or pure-staircase Pooled Q rejects PSS unconditionally.
        model.pooled_q.pre_mix = 0.5;
        model.pooled_q.zoh_rate_hz = 12_000.0;
        assert_eq!(
            check_pss_periodicity_guard(&model, &sig, &sig, &cfg, np),
            PssEligibility::Ineligible(PssFallbackReason::ActiveClockedPooledQ)
        );
        // Pure staircase bitcrusher (`zoh_rate_hz == 0.0` => `zoh_hold_depth_48k() == 0.0`)
        // must also reject PSS and match standard `eval_v5_model_forward` bit-for-bit.
        model.pooled_q.zoh_rate_hz = 0.0;
        model.pooled_q.gamma_bc = 0.75;
        model.pooled_q.beta_q = 4.0;
        model.strips[0].w_in_mid[0] = 1.0;
        model.strips[0].w_ro_lr[0][16] = 1.0;
        assert_eq!(model.pooled_q.zoh_hold_depth_48k(), 0.0);
        assert_eq!(
            check_pss_periodicity_guard(&model, &sig, &sig, &cfg, np),
            PssEligibility::Ineligible(PssFallbackReason::ActiveClockedPooledQ)
        );
        let pss_q_pre = eval_v5_model_pss_forward(&model, &sig, &sig, &cfg, np).unwrap();
        let std_q_pre =
            crate::solver::eval::eval_v5_model_forward(&model, &sig, &sig, &cfg).unwrap();
        assert_eq!(pss_q_pre.out_l, std_q_pre.out_l);
        assert_eq!(pss_q_pre.out_r, std_q_pre.out_r);

        let mut model_no_q = model.clone();
        model_no_q.pooled_q.pre_mix = 0.0;
        let std_no_q =
            crate::solver::eval::eval_v5_model_forward(&model_no_q, &sig, &sig, &cfg).unwrap();
        let q_pre_diff: f64 = pss_q_pre
            .out_l
            .iter()
            .zip(&std_no_q.out_l)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            q_pre_diff > 1.0e-3,
            "pure staircase pre_mix PooledBusQ must remain active, diff={q_pre_diff:.3e}"
        );

        model.pooled_q.pre_mix = 0.0;
        model.pooled_q.post_mix = 0.5;
        assert_eq!(
            check_pss_periodicity_guard(&model, &sig, &sig, &cfg, np),
            PssEligibility::Ineligible(PssFallbackReason::ActiveClockedPooledQ)
        );
        let pss_q_post = eval_v5_model_pss_forward(&model, &sig, &sig, &cfg, np).unwrap();
        let std_q_post =
            crate::solver::eval::eval_v5_model_forward(&model, &sig, &sig, &cfg).unwrap();
        assert_eq!(pss_q_post.out_l, std_q_post.out_l);
        assert_eq!(pss_q_post.out_r, std_q_post.out_r);
        model.pooled_q.post_mix = 0.0;
        model.pooled_q.gamma_bc = 0.0;
        model.pooled_q.beta_q = 0.0;

        // Active TransportQuad rejects PSS.
        model.transport_quads[0].input_gains = [0.5, 0.0, 0.0, 0.0];
        model.transport_quads[0].wet_tap_l = [0.5, 0.0, 0.0, 0.0];
        assert_eq!(
            check_pss_periodicity_guard(&model, &sig, &sig, &cfg, np),
            PssEligibility::Ineligible(PssFallbackReason::ActiveTransportQuad)
        );
    }
}
