//! Repeatability-budget-normalized dual weighting, bounded capped-simplex projection, and
//! composite `UATT_Score` evaluation (`ADR-0029`, `ref[train.pipeline.backbone-trajectory-opt]`).

use core::f64::consts::LN_10;

use dnam_vm::Tier;

use crate::losses::noise_floor::{const_abs_f64, const_exp_f64};
use crate::perceptual::uatt::UattThresholds;

use super::config::{UattDomainRawLoss, UattLossWeights};

/// Number of orthogonal perceptual loss domains tracked by adaptive dual ascent (`0..12`).
pub const N_DUAL_DOMAINS: usize = 12;

/// Entropic mirror ascent step size applied strictly at outer block boundaries (`0.25`).
pub const ETA_DUAL: f64 = 0.25;

/// Minimum active domain dual share on the capped simplex (`0.015`).
pub const PI_MIN: f64 = 0.015;

/// Maximum active domain dual share on the capped simplex (`0.45`).
pub const PI_MAX: f64 = 0.45;

/// Log10 epsilon inside `UattScore_t` (`1e-12`).
pub const EPS_UATT: f64 = 1.0e-12;

/// Smooth repeatability excess transition fraction relative to `Ultra` budget (`0.05`).
pub const PHI_EX_EPS_FRAC: f64 = 0.05;

/// Maximum allowable `Ultra` `UattScore` regression in dB across Pass-2 phase boundaries (`0.25 dB`).
pub const MAX_ULTRA_UATT_SCORE_REGRESSION_DB: f64 = 0.25;

/// Maximum ratio allowed for any previously-passing (`<= 1.0`) `Ultra` domain (`1.25`).
pub const ULTRA_DOMAIN_NON_REGRESSION_RATIO_CAP: f64 = 1.25;

const _: () = assert!(N_DUAL_DOMAINS == 12);
const _: () = assert!(ETA_DUAL > 0.0 && ETA_DUAL <= 1.0);
const _: () = assert!(PI_MIN > 0.0 && PI_MIN < PI_MAX && PI_MAX < 1.0);
const _: () = assert!((N_DUAL_DOMAINS as f64) * PI_MIN < 1.0);
const _: () = assert!((N_DUAL_DOMAINS as f64) * PI_MAX > 1.0);
const _: () = assert!(EPS_UATT > 0.0 && EPS_UATT < 1.0e-9);
const _: () = assert!(PHI_EX_EPS_FRAC > 0.0 && PHI_EX_EPS_FRAC < 1.0);
const _: () =
    assert!(MAX_ULTRA_UATT_SCORE_REGRESSION_DB > 0.0 && MAX_ULTRA_UATT_SCORE_REGRESSION_DB <= 0.5);
const _: () = assert!(ULTRA_DOMAIN_NON_REGRESSION_RATIO_CAP > 1.0);

/// Indexed perceptual domain identifiers participating in the `12`-domain capped dual simplex.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UattDualDomain {
    /// Domain 7: coherence-gated waveform `PhaseLock`.
    PhaseLock = 0,
    /// Domain 1: `36 x 4` ERB × Zone `LTAS`.
    LtasErb = 1,
    /// Domain 2a: `~12 Hz` narrowband harmonic fine structure.
    HarmFine = 2,
    /// Domain 2b: `(1 - gamma^2)`-gated `5-View` signed asymmetry skewness.
    Skew5View = 3,
    /// Domain 3: ERBlet log-envelope + Zone-3 soft crest dynamics.
    DynEnv = 4,
    /// Domain 4a/b: `0.75..150 Hz` modulation spectrum (`dB^2`).
    ModAm = 5,
    /// Domain 4c: phase-invariant diagonal bispectrum.
    Bispectrum = 6,
    /// Domain 5: ERBlet IF phasor + `Spin ±` antisymmetric lag flux.
    FmSpin = 7,
    /// Domain 6: signed complex stereo cross-coherence `IC/IPD` + active `ILD`.
    Stereo = 8,
    /// `#3 EnvOT`: 36-band temporal W1 + ERB 1D `SpecOT`.
    EnvOt = 9,
    /// Domain 8: out-of-band `< 20 Hz` / `> 20 kHz` + Zwicker stopband excess.
    Oob = 10,
    /// `#1 2D-RBA`: noise-floored `1.5-Entmax` residual-band attention.
    Rba = 11,
}

impl UattDualDomain {
    /// All `12` dual domains in canonical index order.
    pub const ALL: [Self; N_DUAL_DOMAINS] = [
        Self::PhaseLock,
        Self::LtasErb,
        Self::HarmFine,
        Self::Skew5View,
        Self::DynEnv,
        Self::ModAm,
        Self::Bispectrum,
        Self::FmSpin,
        Self::Stereo,
        Self::EnvOt,
        Self::Oob,
        Self::Rba,
    ];
}

const C_LN: f64 = LN_10 / 10.0;

/// Computes exact physical unit-matched target budget variances $\tau_{t,d}^2$ for `tier`
/// directly from [`UattThresholds::for_tier`] via compile-time evaluation (`ADR-0029` §2.2).
#[must_use]
pub const fn tier_budget_variances(tier: Tier) -> [f64; N_DUAL_DOMAINS] {
    let th = UattThresholds::for_tier(tier);
    let phase_lock = const_exp_f64(th.phase_lock_db * C_LN);
    let ltas_erb = (C_LN * th.zone_worst_db) * (C_LN * th.zone_worst_db);
    let harm_fine = (C_LN * th.harm_fine_db) * (C_LN * th.harm_fine_db);
    let skew_5view =
        0.5 * (th.skew_amp_err * th.skew_amp_err + th.skew_slope_err * th.skew_slope_err);
    let dyn_env = (C_LN * th.dyn_env_db) * (C_LN * th.dyn_env_db);
    // `eval_mod_am_and_bisp_vjp` computes `(mag_dB - tgt_mag_dB)^2` directly in `dB^2`.
    let mod_am = th.am_mod_db * th.am_mod_db;
    let bispectrum = (0.25 * th.am_mod_db) * (0.25 * th.am_mod_db);
    let fm_spin = th.spin_2d_db * th.spin_2d_db;
    let ild_ln = C_LN * th.ild_db;
    let stereo = 0.6 * (th.ipd_err * th.ipd_err) + 0.4 * (ild_ln * ild_ln);
    let env_ot = dyn_env;
    let oob_raw = const_exp_f64(th.artifacts_db * C_LN) - 1.0;
    let oob = if oob_raw < 0.05 { 0.05 } else { oob_raw };
    let rba = (C_LN * th.ltas_max_db) * (C_LN * th.ltas_max_db);
    [
        phase_lock, ltas_erb, harm_fine, skew_5view, dyn_env, mod_am, bispectrum, fm_spin, stereo,
        env_ot, oob, rba,
    ]
}

/// Compile-time `Ultra` budget variances $\tau_{\mathrm{Ultra},d}^2$.
pub const ULTRA_TAU_SQ: [f64; N_DUAL_DOMAINS] = tier_budget_variances(Tier::Ultra);

/// Compile-time smooth repeatability excess widths $\epsilon_{s,\mathrm{sq},d} = 0.05 \tau_{\mathrm{Ultra},d}^2$.
pub const ULTRA_PHI_EX_EPS_SQ: [f64; N_DUAL_DOMAINS] = {
    let mut out = [0.0_f64; N_DUAL_DOMAINS];
    let mut d = 0_usize;
    while d < N_DUAL_DOMAINS {
        out[d] = PHI_EX_EPS_FRAC * ULTRA_TAU_SQ[d];
        d += 1;
    }
    out
};

const _: () = {
    let lite = tier_budget_variances(Tier::Lite);
    let full = tier_budget_variances(Tier::Full);
    let pro = tier_budget_variances(Tier::Pro);
    let ultra = ULTRA_TAU_SQ;
    let mut d = 0_usize;
    while d < N_DUAL_DOMAINS {
        assert!(lite[d].is_finite() && lite[d] > 0.0);
        assert!(full[d].is_finite() && full[d] > 0.0);
        assert!(pro[d].is_finite() && pro[d] > 0.0);
        assert!(ultra[d].is_finite() && ultra[d] > 0.0);
        assert!(lite[d] > full[d] && full[d] > pro[d] && pro[d] > ultra[d]);
        assert!(ULTRA_PHI_EX_EPS_SQ[d].is_finite() && ULTRA_PHI_EX_EPS_SQ[d] > 0.0);
        d += 1;
    }
    // Verify `mod_am` is in `dB^2` (`0.30^2 == 0.09` for Ultra), not `(ln 10 / 10)^2`.
    assert!(const_abs_f64(ultra[UattDualDomain::ModAm as usize] - 0.09) < 1.0e-12);
};

/// Projects non-negative dual weights `raw_pi` onto the active bounded capped simplex
/// `{ pi_d in [pi_min, pi_max] for active[d], 0 otherwise, sum pi_d = 1 }` via log-space KL
/// water-filling bisection (`ADR-0029` §2.2).
#[must_use]
pub fn project_capped_simplex(
    raw_pi: &[f64; N_DUAL_DOMAINS],
    active: [bool; N_DUAL_DOMAINS],
    pi_min: f64,
    pi_max: f64,
) -> [f64; N_DUAL_DOMAINS] {
    let mut out = [0.0_f64; N_DUAL_DOMAINS];
    let n_act = active.iter().filter(|&&a| a).count();
    if n_act == 0 {
        return out;
    }
    if n_act == 1 {
        for d in 0..N_DUAL_DOMAINS {
            if active[d] {
                out[d] = 1.0;
            }
        }
        return out;
    }
    let n_f = n_act as f64;
    if n_f * pi_min >= 1.0 - 1.0e-12 || n_f * pi_max <= 1.0 + 1.0e-12 || pi_min >= pi_max {
        let uniform = 1.0 / n_f;
        for d in 0..N_DUAL_DOMAINS {
            if active[d] {
                out[d] = uniform;
            }
        }
        return out;
    }

    let mut p = [0.0_f64; N_DUAL_DOMAINS];
    let mut ln_lo = f64::INFINITY;
    let mut ln_hi = f64::NEG_INFINITY;
    for d in 0..N_DUAL_DOMAINS {
        if active[d] {
            let v = if raw_pi[d].is_finite() && raw_pi[d] > 1.0e-30 {
                raw_pi[d]
            } else {
                1.0e-30
            };
            p[d] = v;
            ln_lo = ln_lo.min((pi_min / v).ln());
            ln_hi = ln_hi.max((pi_max / v).ln());
        }
    }

    for _ in 0..64 {
        let ln_mid = 0.5 * (ln_lo + ln_hi);
        let alpha = ln_mid.exp();
        let mut s = 0.0_f64;
        for d in 0..N_DUAL_DOMAINS {
            if active[d] {
                s += (alpha * p[d]).clamp(pi_min, pi_max);
            }
        }
        if s < 1.0 {
            ln_lo = ln_mid;
        } else {
            ln_hi = ln_mid;
        }
    }

    let alpha = (0.5 * (ln_lo + ln_hi)).exp();
    let mut sum = 0.0_f64;
    for d in 0..N_DUAL_DOMAINS {
        if active[d] {
            let v = (alpha * p[d]).clamp(pi_min, pi_max);
            out[d] = v;
            sum += v;
        }
    }
    if sum > 0.0 && (sum - 1.0).abs() > 1.0e-14 {
        let diff = 1.0 - sum;
        let mut adjustable = 0_usize;
        for d in 0..N_DUAL_DOMAINS {
            if active[d]
                && ((diff > 0.0 && out[d] < pi_max - 1.0e-15)
                    || (diff < 0.0 && out[d] > pi_min + 1.0e-15))
            {
                adjustable += 1;
            }
        }
        if adjustable > 0 {
            let delta = diff / (adjustable as f64);
            for d in 0..N_DUAL_DOMAINS {
                if active[d]
                    && ((diff > 0.0 && out[d] < pi_max - 1.0e-15)
                        || (diff < 0.0 && out[d] > pi_min + 1.0e-15))
                {
                    out[d] = (out[d] + delta).clamp(pi_min, pi_max);
                }
            }
        }
    }
    out
}

/// Computes per-domain repeatability-budget ratios $r_{t,d} = \mathrm{raw}_d / \tau_{t,d}^2$.
#[must_use]
pub fn domain_ratios(
    tier: Tier,
    raw: &UattDomainRawLoss,
    active: [bool; N_DUAL_DOMAINS],
) -> [f64; N_DUAL_DOMAINS] {
    let tau_sq = tier_budget_variances(tier);
    let vals = raw.as_dual_array();
    let mut ratios = [0.0_f64; N_DUAL_DOMAINS];
    for d in 0..N_DUAL_DOMAINS {
        if active[d] {
            let v = vals[d];
            ratios[d] = if v.is_finite() {
                v.max(0.0) / tau_sq[d]
            } else {
                f64::INFINITY
            };
        }
    }
    ratios
}

/// Computes the dual-weight-invariant composite `UattScore_t` in dB (`<= 0.0` means average
/// active squared error is inside tier `tier`'s UATT budget).
#[must_use]
pub fn uatt_score_db(tier: Tier, raw: &UattDomainRawLoss, active: [bool; N_DUAL_DOMAINS]) -> f64 {
    let n_act = active.iter().filter(|&&a| a).count();
    if n_act == 0 {
        return -120.0;
    }
    let ratios = domain_ratios(tier, raw, active);
    let mut sum = 0.0_f64;
    for d in 0..N_DUAL_DOMAINS {
        if active[d] {
            if !ratios[d].is_finite() {
                return f64::NAN;
            }
            sum += ratios[d];
        }
    }
    10.0 * ((sum / (n_act as f64)) + EPS_UATT).log10()
}

/// Computes `max_{d active} r_{t,d}` (`<= 1.0` means every active domain clears tier `tier` budget).
#[must_use]
pub fn uatt_max_ratio(tier: Tier, raw: &UattDomainRawLoss, active: [bool; N_DUAL_DOMAINS]) -> f64 {
    let ratios = domain_ratios(tier, raw, active);
    let mut mx = 0.0_f64;
    for d in 0..N_DUAL_DOMAINS {
        if active[d] {
            if !ratios[d].is_finite() {
                return f64::INFINITY;
            }
            mx = mx.max(ratios[d]);
        }
    }
    mx
}

/// Outer-boundary adaptive dual-multiplier controller for one SONA tier (`ADR-0029` §2.2).
///
/// Updates strictly between outer optimization blocks (never inside Strong Wolfe line searches).
#[derive(Clone, Debug, PartialEq)]
pub struct AdaptiveDualWeights {
    /// Target SONA tier whose [`UattThresholds`] normalize domain residuals.
    pub tier: Tier,
    /// Active domain mask (`false` zeroes gradient weight and simplex share).
    pub active: [bool; N_DUAL_DOMAINS],
    /// Normalized dual probability shares on the capped simplex `[PI_MIN, PI_MAX]`.
    pub shares: [f64; N_DUAL_DOMAINS],
    /// Effective normalized weights `shares[d] / tau_{tier, d}^2`.
    pub weights: [f64; N_DUAL_DOMAINS],
}

impl AdaptiveDualWeights {
    /// Initializes balanced capped-simplex shares across `active` domains for `tier`.
    #[must_use]
    pub fn new(tier: Tier, active: [bool; N_DUAL_DOMAINS]) -> Self {
        let mut init_raw = [0.0_f64; N_DUAL_DOMAINS];
        for d in 0..N_DUAL_DOMAINS {
            if active[d] {
                init_raw[d] = 1.0;
            }
        }
        let shares = project_capped_simplex(&init_raw, active, PI_MIN, PI_MAX);
        let tau_sq = tier_budget_variances(tier);
        let mut weights = [0.0_f64; N_DUAL_DOMAINS];
        for d in 0..N_DUAL_DOMAINS {
            if active[d] {
                weights[d] = shares[d] / tau_sq[d];
            }
        }
        Self {
            tier,
            active,
            shares,
            weights,
        }
    }

    /// Performs one outer-boundary bounded entropic mirror ascent step from unweighted `raw`
    /// residuals, projecting back onto `[PI_MIN, PI_MAX]` (`sum == 1`).
    pub fn step_outer(&mut self, raw: &UattDomainRawLoss) {
        let ratios = domain_ratios(self.tier, raw, self.active);
        let mut tilde = [0.0_f64; N_DUAL_DOMAINS];
        for d in 0..N_DUAL_DOMAINS {
            if self.active[d] {
                let r_d = if ratios[d].is_finite() {
                    ratios[d]
                } else {
                    1.0e3
                };
                let log_r = r_d.max(1.0e-3).ln().clamp(-2.0, 2.0);
                tilde[d] = self.shares[d] * (ETA_DUAL * log_r).exp();
            }
        }
        self.shares = project_capped_simplex(&tilde, self.active, PI_MIN, PI_MAX);
        let tau_sq = tier_budget_variances(self.tier);
        for d in 0..N_DUAL_DOMAINS {
            self.weights[d] = if self.active[d] {
                self.shares[d] / tau_sq[d]
            } else {
                0.0
            };
        }
    }

    /// Converts current dual multipliers into [`UattLossWeights`] (`w_tf_sinkhorn = 0`, `w_mse = 0`).
    #[must_use]
    pub const fn to_uatt_weights(&self) -> UattLossWeights {
        UattLossWeights {
            w_phase_lock: self.weights[0],
            w_ltas_erb: self.weights[1],
            w_harm_fine: self.weights[2],
            w_skew_5view: self.weights[3],
            w_dyn_env: self.weights[4],
            w_mod_am: self.weights[5],
            w_bispectrum: self.weights[6],
            w_fm_spin: self.weights[7],
            w_stereo: self.weights[8],
            w_env_ot: self.weights[9],
            w_oob: self.weights[10],
            w_rba: self.weights[11],
            w_tf_sinkhorn: 0.0,
            w_mse: 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::TrainError;
    use crate::linalg::coords::ParamBoundSpec;
    use crate::linalg::ssbroyden::{SsBroydenConfig, SsBroydenState};

    #[test]
    fn test_tier_budget_variances_unit_scale_and_monotonicity() {
        let ultra = tier_budget_variances(Tier::Ultra);
        let pro = tier_budget_variances(Tier::Pro);
        let full = tier_budget_variances(Tier::Full);
        let lite = tier_budget_variances(Tier::Lite);
        // `mod_am` must be `am_mod_db(Ultra)^2 = 0.09` in `dB^2`, NOT `(ln 10 / 10)^2`.
        assert!((ultra[UattDualDomain::ModAm as usize] - 0.09).abs() < 1.0e-12);
        assert!((ultra[UattDualDomain::PhaseLock as usize] - 10.0_f64.powf(-3.4)).abs() < 1.0e-12);
        // `stereo` matches `0.6 * ipd^2 + 0.4 * (c_ln * ild_db)^2`.
        let c_ln = LN_10 / 10.0;
        let exp_stereo = 0.6 * 0.05_f64.powi(2) + 0.4 * (c_ln * 0.3_f64).powi(2);
        assert!((ultra[UattDualDomain::Stereo as usize] - exp_stereo).abs() < 1.0e-12);
        for d in 0..N_DUAL_DOMAINS {
            assert!(lite[d] > full[d] && full[d] > pro[d] && pro[d] > ultra[d]);
        }
    }

    #[test]
    fn test_capped_simplex_projection_and_uatt_score_invariance() {
        // Extreme 1e-12..1e+12 weights and partial masks (6..=12 active domains).
        let raw_extreme = [
            1.0e-12, 1.0e12, 1.0e-6, 1.0e6, 0.25, 4.0, 1.0e-10, 1.0e9, 0.0, 2.0, 1.0e-3, 50.0,
        ];
        for n_act in [6_usize, 9, 12] {
            let mut active = [false; N_DUAL_DOMAINS];
            for slot in active.iter_mut().take(n_act) {
                *slot = true;
            }
            let pi = project_capped_simplex(&raw_extreme, active, PI_MIN, PI_MAX);
            let sum: f64 = pi.iter().sum();
            assert!((sum - 1.0).abs() < 1.0e-12, "n_act={n_act} sum={sum}");
            for d in 0..N_DUAL_DOMAINS {
                if active[d] {
                    assert!(
                        pi[d] >= PI_MIN - 1.0e-14 && pi[d] <= PI_MAX + 1.0e-14,
                        "n_act={n_act} pi[{d}]={}",
                        pi[d]
                    );
                } else {
                    assert_eq!(pi[d], 0.0);
                }
            }
        }
        // Degenerate single-active and zero-active masks.
        let mut one = [false; N_DUAL_DOMAINS];
        one[3] = true;
        let pi_one = project_capped_simplex(&raw_extreme, one, PI_MIN, PI_MAX);
        assert_eq!(pi_one[3], 1.0);
        assert_eq!(
            project_capped_simplex(&raw_extreme, [false; N_DUAL_DOMAINS], PI_MIN, PI_MAX),
            [0.0; N_DUAL_DOMAINS]
        );

        // `UattScore_t` is 0.0 dB at budget (`raw == tau^2`), -6.02 dB at 0.25 * tau^2, and
        // invariant to dual weight updates.
        let active = [true; N_DUAL_DOMAINS];
        let tau = tier_budget_variances(Tier::Ultra);
        let at_budget = UattDomainRawLoss::from_dual_array(&tau);
        let quarter_budget = UattDomainRawLoss::from_dual_array(&tau.map(|v| 0.25 * v));
        assert!(uatt_score_db(Tier::Ultra, &at_budget, active).abs() < 1.0e-9);
        assert!((uatt_score_db(Tier::Ultra, &quarter_budget, active) + 6.020_599_9).abs() < 1.0e-4);
        assert!((uatt_max_ratio(Tier::Ultra, &at_budget, active) - 1.0).abs() < 1.0e-12);

        let mut dual = AdaptiveDualWeights::new(Tier::Ultra, active);
        let s0 = uatt_score_db(Tier::Ultra, &at_budget, active);
        let mut spike = at_budget;
        spike.mod_am *= 16.0;
        for _ in 0..4 {
            dual.step_outer(&spike);
        }
        assert!(dual.shares[UattDualDomain::ModAm as usize] > 1.0 / 12.0);
        assert!((dual.shares.iter().sum::<f64>() - 1.0).abs() < 1.0e-12);
        let s1 = uatt_score_db(Tier::Ultra, &at_budget, active);
        assert_eq!(s0, s1);
    }

    #[test]
    fn test_ssbroyden_outer_dual_updates_with_reset_history_preserve_strong_wolfe_descent() {
        // Minimize 2-domain quadratic `(w0 * x0^2 + w1 * x1^2)` across outer blocks where dual
        // multipliers update strictly between blocks with immediate `reset_history()`.
        let bounds = [ParamBoundSpec::Free, ParamBoundSpec::Free];
        let cfg = SsBroydenConfig {
            max_iters: 6,
            dense_dim_threshold: 8,
            ..SsBroydenConfig::default()
        };
        let active = {
            let mut m = [false; N_DUAL_DOMAINS];
            m[UattDualDomain::PhaseLock as usize] = true;
            m[UattDualDomain::LtasErb as usize] = true;
            m
        };
        let mut dual = AdaptiveDualWeights::new(Tier::Ultra, active);
        let mut x = [0.8_f64, -1.2_f64];
        let mut state = SsBroydenState::new(2, &cfg, None);
        let mut prev_uatt = f64::INFINITY;

        for _blk in 0..4 {
            let w_vec = dual.to_uatt_weights();
            let res = state
                .minimize_scaled_with_state(&x, &bounds, None, &cfg, |px, grad_opt| {
                    let raw0 = px[0] * px[0];
                    let raw1 = px[1] * px[1];
                    if let Some(g) = grad_opt {
                        g[0] = 2.0 * w_vec.w_phase_lock * px[0];
                        g[1] = 2.0 * w_vec.w_ltas_erb * px[1];
                    }
                    Ok::<f64, TrainError>(w_vec.w_phase_lock * raw0 + w_vec.w_ltas_erb * raw1)
                })
                .expect("ssbroyden block");
            x = [res.best_params[0], res.best_params[1]];
            let raw = UattDomainRawLoss {
                phase_lock: x[0] * x[0],
                ltas_erb: x[1] * x[1],
                ..UattDomainRawLoss::default()
            };
            let score = uatt_score_db(Tier::Ultra, &raw, active);
            assert!(
                score <= prev_uatt + 1.0e-9,
                "score regressed: {score} > {prev_uatt}"
            );
            prev_uatt = score;
            dual.step_outer(&raw);
            state.reset_history(None);
        }
        assert!(x[0].abs() < 1.0e-5 && x[1].abs() < 1.0e-5, "x={x:?}");
    }
}
