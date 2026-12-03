#![forbid(unsafe_code)]
//! Generic 3-Band Rectangular Joint Energy-Interval Audit & Noise-Qualified Ratio Algebra
//! (`metrics::intervals`).
//!
//! Pure energy-interval math decoupled from any specific filterbank (`ref[qual.besr.uncertain-floor]`,
//! `ref[qual.besr.joint-intervals]`, `ref[qual.besr.noise-subtracted]`).

use dnam_train::losses::ONE_DB_POWER_FACTOR;

/// Branch-free compile-time `|x|` for `f64`.
#[inline]
#[must_use]
const fn const_abs_f64(x: f64) -> f64 {
    if x < 0.0 { -x } else { x }
}

/// Compile-time `ln(x)` via `atanh` transform for `x > 0` near `[0.5, 4.0]`.
#[must_use]
const fn const_ln_f64_near_unity(x: f64) -> f64 {
    let t = (x - 1.0) / (x + 1.0);
    let t2 = t * t;
    let mut term = t;
    let mut sum = 0.0_f64;
    let mut k = 0_u32;
    while k < 32 {
        sum += term / ((2 * k + 1) as f64);
        term *= t2;
        k += 1;
    }
    2.0 * sum
}

/// Worst-band bound offset $10 \log_{10}(3) \approx 4.771212547\text{ dB}$ (`ref[qual.besr.noise-subtracted]`).
pub const BESR_WORST_BAND_OFFSET_DB: f64 =
    10.0 * const_ln_f64_near_unity(3.0) / std::f64::consts::LN_10;
const _: () = assert!(const_abs_f64(BESR_WORST_BAND_OFFSET_DB - 4.771_212_547_196_624) < 1.0e-14);

/// Uncertain noise-floor interval certification status (`ref[qual.besr.uncertain-floor]`, `ref[qual.besr.joint-intervals]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntervalAuditDecision {
    /// Upper bound $c_+ \le \tau$ and all per-band upper bounds pass (`Guaranteed Pass`).
    CertifiedPass,
    /// Lower bound $c_- > \tau$ or any per-band lower bound fails (`Guaranteed Failure`).
    CertifiedFail,
    /// Bounds straddle a band or composite threshold (`Unavailable / Ambiguous`).
    IndeterminateRequiresQuieterCapture,
}

/// Per-band (`[0, 1, 2]`) and composite sum-denominator energy-ratio evaluation report
/// (`ref[qual.besr.noise-subtracted]`, `ref[qual.besr.zero-denominator]`, `ref[qual.besr.noise-qualified]`).
#[derive(Clone, Debug, PartialEq)]
pub struct BesrReport {
    /// Whether the inputs and floor energies were finite, non-negative, excited (`>= 1` active band),
    /// and free of zero-denominator collapse.
    pub valid: bool,
    /// Raw target band energies $Y_b$.
    pub sig_energy: [f64; 3],
    /// Raw residual band energies $R_b$.
    pub err_energy: [f64; 3],
    /// Expected noise/floor band energies $F_b$.
    pub noise_energy: [f64; 3],
    /// Raw noise-subtracted linear ratio `max(0, R - F) / (Y + F)`.
    pub band_esr_lin: [f64; 3],
    /// Raw noise-subtracted ratio in dB (`-inf` for `0`, `+inf` for collapse).
    pub band_esr_db: [f64; 3],
    /// Active band mask (`Y_b > 0 || F_b > 0`).
    pub active_bands: [bool; 3],
    /// Whether any zero-denominator band (`Y_b + F_b == 0`) had positive residual error `R_b > 0`.
    pub denominator_collapse: [bool; 3],
    /// Raw equal-weight 3-band linear average `(ESR_0 + ESR_1 + ESR_2) / 3`.
    pub besr_lin: f64,
    /// Raw composite ratio in dB ($10 \log_{10}(\text{bESR}_{\text{lin}})$).
    pub besr_db: f64,
    /// Worst single-band raw ratio in dB.
    pub worst_band_db: f64,
}

/// Tier-specific noise-qualified acceptance report (`ref[qual.besr.noise-qualified]`).
#[derive(Clone, Debug, PartialEq)]
pub struct NoiseQualifiedBesrEvaluation {
    /// Which bands qualified for the 3-condition noise-limited exception.
    pub qualified_band_mask: [bool; 3],
    /// Per-band pass status (either `ESR_b <= 10^{g_{b,t}/10}` or noise-qualified).
    pub band_passes: [bool; 3],
    /// Noise-qualified linear composite (qualifying bands zeroed, divisor strictly **3**).
    pub qualified_besr_lin: f64,
    /// Noise-qualified composite in dB.
    pub qualified_besr_db: f64,
    /// Overall pass (`valid && all band_passes && qualified_besr_lin <= 10^{comp/10}`).
    pub passes: bool,
}

/// Detailed rectangular interval audit bounds (`[r_-, r_+]`, `[c_-, c_+]`, and decision).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointIntervalAuditReport {
    /// Unqualified raw bounds `[r_-, r_+]` per band.
    pub raw_bounds_lin: [[f64; 2]; 3],
    /// Noise-qualified bounds `[c_-, c_+]` per band.
    pub qualified_bounds_lin: [[f64; 2]; 3],
    /// Composite lower bound $c_-$.
    pub composite_c_minus: f64,
    /// Composite upper bound $c_+$.
    pub composite_c_plus: f64,
    /// Sound interval audit decision.
    pub decision: IntervalAuditDecision,
}

#[inline]
fn raw_band_esr_ratio(y: f64, r: f64, f: f64) -> (f64, bool) {
    if !y.is_finite() || !r.is_finite() || !f.is_finite() || y < 0.0 || r < 0.0 || f < 0.0 {
        return (f64::INFINITY, true);
    }
    let denom = y + f;
    if denom.is_finite() {
        if denom > 0.0 {
            ((r - f).max(0.0) / denom, false)
        } else if r == 0.0 {
            (0.0, false)
        } else {
            (f64::INFINITY, true)
        }
    } else {
        let half_denom = 0.5 * y + 0.5 * f;
        ((0.5 * r - 0.5 * f).max(0.0) / half_denom, false)
    }
}

#[inline]
fn snr_below_neg_goal_db(y: f64, f: f64, goal_db: f64, slack_db: f64) -> bool {
    if f <= 0.0 {
        return false;
    }
    if y <= 0.0 {
        return true;
    }
    let req_snr = 10.0_f64.powf(-goal_db / 10.0);
    let ratio = y / f;
    if req_snr >= f64::MIN_POSITIVE
        && req_snr.is_finite()
        && ratio >= f64::MIN_POSITIVE
        && ratio.is_finite()
    {
        ratio < req_snr
    } else {
        10.0 * (y.log10() - f.log10()) < -goal_db + slack_db
    }
}

/// Computes [`BesrReport`] using the exact sum-denominator formula
/// $\text{ESR}_b = \max(0, R_b - F_b) / (Y_b + F_b)$ (`ref[qual.besr.noise-subtracted]`,
/// `ref[qual.besr.zero-denominator]`).
#[must_use]
pub fn evaluate_besr_from_band_energies(
    sig_energy: [f64; 3],
    err_energy: [f64; 3],
    noise_energy: [f64; 3],
) -> BesrReport {
    let inputs_ok = sig_energy.iter().all(|&v| v.is_finite() && v >= 0.0)
        && err_energy.iter().all(|&v| v.is_finite() && v >= 0.0)
        && noise_energy.iter().all(|&v| v.is_finite() && v >= 0.0);

    if !inputs_ok {
        return BesrReport {
            valid: false,
            sig_energy,
            err_energy,
            noise_energy,
            band_esr_lin: [f64::INFINITY; 3],
            band_esr_db: [f64::INFINITY; 3],
            active_bands: [false; 3],
            denominator_collapse: [true; 3],
            besr_lin: f64::INFINITY,
            besr_db: f64::INFINITY,
            worst_band_db: f64::INFINITY,
        };
    }

    let mut band_esr_lin = [0.0_f64; 3];
    let mut band_esr_db = [f64::NEG_INFINITY; 3];
    let mut active_bands = [false; 3];
    let mut denominator_collapse = [false; 3];

    for b in 0..3 {
        let (y, r, f) = (sig_energy[b], err_energy[b], noise_energy[b]);
        active_bands[b] = y > 0.0 || f > 0.0;
        let (esr, collapsed) = raw_band_esr_ratio(y, r, f);
        denominator_collapse[b] = collapsed;
        band_esr_lin[b] = esr;
        band_esr_db[b] = if esr == 0.0 {
            f64::NEG_INFINITY
        } else if esr.is_infinite() {
            f64::INFINITY
        } else {
            10.0 * esr.log10()
        };
    }

    let besr_lin = (band_esr_lin[0] + band_esr_lin[1] + band_esr_lin[2]) / 3.0;
    let besr_db = if besr_lin == 0.0 {
        f64::NEG_INFINITY
    } else if besr_lin.is_infinite() {
        f64::INFINITY
    } else {
        10.0 * besr_lin.log10()
    };
    let worst_band_db = band_esr_db[0].max(band_esr_db[1]).max(band_esr_db[2]);

    BesrReport {
        valid: !denominator_collapse.iter().any(|&c| c) && active_bands.iter().any(|&a| a),
        sig_energy,
        err_energy,
        noise_energy,
        band_esr_lin,
        band_esr_db,
        active_bands,
        denominator_collapse,
        besr_lin,
        besr_db,
        worst_band_db,
    }
}

/// Evaluates noise-limited per-band and composite qualification against `per_band_goals_db` and
/// `composite_goal_db` (`ref[qual.besr.noise-qualified]`).
#[must_use]
pub fn evaluate_noise_qualified_besr(
    report: &BesrReport,
    per_band_goals_db: [f64; 3],
    composite_goal_db: f64,
) -> NoiseQualifiedBesrEvaluation {
    if !report.valid
        || !per_band_goals_db.iter().all(|g| g.is_finite())
        || !composite_goal_db.is_finite()
    {
        return NoiseQualifiedBesrEvaluation {
            qualified_band_mask: [false; 3],
            band_passes: [false; 3],
            qualified_besr_lin: f64::INFINITY,
            qualified_besr_db: f64::INFINITY,
            passes: false,
        };
    }

    let mut qualified_band_mask = [false; 3];
    let mut band_passes = [false; 3];
    let mut qual_sum = 0.0_f64;

    for b in 0..3 {
        let g_db = per_band_goals_db[b];
        let g_lin = 10.0_f64.powf(g_db / 10.0);
        let (y, r, f) = (
            report.sig_energy[b],
            report.err_energy[b],
            report.noise_energy[b],
        );

        let qualifies = f > 0.0
            && report.band_esr_lin[b].is_finite()
            && snr_below_neg_goal_db(y, f, g_db, 0.0)
            && r <= ONE_DB_POWER_FACTOR * f;

        if qualifies {
            qualified_band_mask[b] = true;
            band_passes[b] = true;
        } else {
            band_passes[b] = report.band_esr_lin[b].is_finite() && report.band_esr_lin[b] <= g_lin;
            qual_sum += report.band_esr_lin[b];
        }
    }

    let qualified_besr_lin = qual_sum / 3.0;
    let qualified_besr_db = if qualified_besr_lin == 0.0 {
        f64::NEG_INFINITY
    } else {
        10.0 * qualified_besr_lin.log10()
    };
    let comp_tau = 10.0_f64.powf(composite_goal_db / 10.0);
    let passes = band_passes.iter().all(|&p| p)
        && qualified_besr_lin.is_finite()
        && qualified_besr_lin <= comp_tau;

    NoiseQualifiedBesrEvaluation {
        qualified_band_mask,
        band_passes,
        qualified_besr_lin,
        qualified_besr_db,
        passes,
    }
}

/// Evaluates whether a [`BesrReport`] passes a uniform composite threshold `threshold_db`.
#[must_use]
pub fn check_noise_qualified_besr_acceptance(report: &BesrReport, threshold_db: f64) -> bool {
    evaluate_noise_qualified_besr(report, [threshold_db; 3], threshold_db).passes
}

/// Evaluates the exact 5-row rectangular joint-interval bounds for $Y \in [Y_-, Y_+]$,
/// $R \in [R_-, R_+]$, and $F \in [F_-, F_+]$ against `per_band_goals_db` and `composite_goal_db`
/// (`ref[qual.besr.uncertain-floor]`, `ref[qual.besr.joint-intervals]`).
#[must_use]
pub fn evaluate_joint_energy_interval_audit(
    y_intervals: [[f64; 2]; 3],
    r_intervals: [[f64; 2]; 3],
    f_intervals: [[f64; 2]; 3],
    per_band_goals_db: [f64; 3],
    composite_goal_db: f64,
) -> JointIntervalAuditReport {
    let valid_iv = |iv: &[[f64; 2]; 3]| {
        iv.iter()
            .all(|&[lo, hi]| lo.is_finite() && hi.is_finite() && lo >= 0.0 && lo <= hi)
    };
    if !valid_iv(&y_intervals)
        || !valid_iv(&r_intervals)
        || !valid_iv(&f_intervals)
        || !per_band_goals_db.iter().all(|g| g.is_finite())
        || !composite_goal_db.is_finite()
    {
        return JointIntervalAuditReport {
            raw_bounds_lin: [[0.0, f64::INFINITY]; 3],
            qualified_bounds_lin: [[0.0, f64::INFINITY]; 3],
            composite_c_minus: 0.0,
            composite_c_plus: f64::INFINITY,
            decision: IntervalAuditDecision::IndeterminateRequiresQuieterCapture,
        };
    }

    let q = ONE_DB_POWER_FACTOR;
    let qual_c = |y: f64, r: f64, f: f64, g_db: f64, slack_db: f64| -> f64 {
        if f > 0.0 && r <= q * f && snr_below_neg_goal_db(y, f, g_db, slack_db) {
            0.0
        } else {
            raw_band_esr_ratio(y, r, f).0
        }
    };

    let mut raw_bounds_lin = [[0.0_f64; 2]; 3];
    let mut qualified_bounds_lin = [[0.0_f64; 2]; 3];
    let mut all_bands_pass_upper = true;
    let mut any_band_fails_lower = false;

    for b in 0..3 {
        let [y_lo, y_hi] = y_intervals[b];
        let [r_lo, r_hi] = r_intervals[b];
        let [f_lo, f_hi] = f_intervals[b];
        let g_db = per_band_goals_db[b];
        let g = 10.0_f64.powf(g_db / 10.0);
        let req_snr = 10.0_f64.powf(-g_db / 10.0);

        let r_minus = raw_band_esr_ratio(y_hi, r_lo, f_hi).0;
        let r_plus = raw_band_esr_ratio(y_lo, r_hi, f_lo).0;
        raw_bounds_lin[b] = [r_minus, r_plus];

        let raw_c_plus = if f_lo == 0.0 || r_hi > q * f_lo {
            qual_c(y_lo, r_hi, f_lo, g_db, -1.0e-11)
        } else if snr_below_neg_goal_db(y_hi, f_lo, g_db, -1.0e-11) {
            0.0
        } else {
            let mut y_req = f_lo * req_snr;
            if y_req.is_finite()
                && y_req > 0.0
                && f64::from_bits(y_req.to_bits() - 1) / f_lo >= req_snr
            {
                y_req = f64::from_bits(y_req.to_bits() - 1);
            }
            let y_eff = if y_req.is_finite() {
                y_lo.max(y_req)
            } else {
                y_lo
            };
            raw_band_esr_ratio(y_eff, r_hi, f_lo).0
        };

        let c_minus =
            if f_hi > 0.0 && r_lo <= q * f_hi && snr_below_neg_goal_db(y_lo, f_hi, g_db, 1.0e-11) {
                0.0
            } else {
                qual_c(y_hi, r_lo, f_hi, g_db, 1.0e-11)
            };
        let c_plus = raw_c_plus.max(c_minus);

        qualified_bounds_lin[b] = [c_minus, c_plus];
        if !c_plus.is_finite() || c_plus > g {
            all_bands_pass_upper = false;
        }
        if !c_minus.is_finite() || c_minus > g {
            any_band_fails_lower = true;
        }
    }

    let comp_c_minus =
        (qualified_bounds_lin[0][0] + qualified_bounds_lin[1][0] + qualified_bounds_lin[2][0])
            / 3.0;
    let comp_c_plus =
        (qualified_bounds_lin[0][1] + qualified_bounds_lin[1][1] + qualified_bounds_lin[2][1])
            / 3.0;
    let tau = 10.0_f64.powf(composite_goal_db / 10.0);
    let comp_fails_lower = !comp_c_minus.is_finite() || comp_c_minus > tau;
    let comp_passes_upper = comp_c_plus.is_finite() && comp_c_plus <= tau;

    let any_band_excited = (0..3).any(|b| y_intervals[b][1] > 0.0 || f_intervals[b][1] > 0.0);
    let decision = if !any_band_excited {
        if any_band_fails_lower || comp_fails_lower {
            IntervalAuditDecision::CertifiedFail
        } else {
            IntervalAuditDecision::IndeterminateRequiresQuieterCapture
        }
    } else if all_bands_pass_upper && comp_passes_upper {
        IntervalAuditDecision::CertifiedPass
    } else if any_band_fails_lower || comp_fails_lower {
        IntervalAuditDecision::CertifiedFail
    } else {
        IntervalAuditDecision::IndeterminateRequiresQuieterCapture
    };

    JointIntervalAuditReport {
        raw_bounds_lin,
        qualified_bounds_lin,
        composite_c_minus: comp_c_minus,
        composite_c_plus: comp_c_plus,
        decision,
    }
}

/// Evaluates uncertain floor bounds `[0, noise_floor_upper[b]]` for fixed observed `(Y_b, R_b)`
/// (`ref[qual.besr.uncertain-floor]`).
#[must_use]
pub fn evaluate_uncertain_noise_interval_bounds(
    noisy_sig_energy: [f64; 3],
    noisy_err_energy: [f64; 3],
    noise_floor_upper: [f64; 3],
    threshold_db: f64,
) -> (f64, f64, IntervalAuditDecision) {
    let y_iv = noisy_sig_energy.map(|y| [y, y]);
    let r_iv = noisy_err_energy.map(|r| [r, r]);
    let f_iv = noise_floor_upper.map(|f_hi| [0.0, f_hi]);
    let rep =
        evaluate_joint_energy_interval_audit(y_iv, r_iv, f_iv, [threshold_db; 3], threshold_db);
    (rep.composite_c_minus, rep.composite_c_plus, rep.decision)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_joint_interval_audit_and_noise_qualified_ratio_guards() {
        let bad_iv = evaluate_joint_energy_interval_audit(
            [[1.0, 0.5]; 3],
            [[0.0, 0.0]; 3],
            [[0.0, 0.0]; 3],
            [-20.0; 3],
            -20.0,
        );
        assert_eq!(
            bad_iv.decision,
            IntervalAuditDecision::IndeterminateRequiresQuieterCapture
        );

        let (_, _, dec_pass) = evaluate_uncertain_noise_interval_bounds(
            [1.0, 1.0, 1.0],
            [1.0e-5, 1.0e-5, 1.0e-5],
            [1.0e-6, 1.0e-6, 1.0e-6],
            -30.0,
        );
        assert_eq!(dec_pass, IntervalAuditDecision::CertifiedPass);

        let (_, _, dec_fail) = evaluate_uncertain_noise_interval_bounds(
            [1.0, 1.0, 1.0],
            [0.5, 0.5, 0.5],
            [1.0e-4, 1.0e-4, 1.0e-4],
            -20.0,
        );
        assert_eq!(dec_fail, IntervalAuditDecision::CertifiedFail);

        let collapse_rep = evaluate_besr_from_band_energies([0.0; 3], [1.0, 0.0, 0.0], [0.0; 3]);
        assert!(!collapse_rep.valid && collapse_rep.denominator_collapse[0]);
        assert!(!evaluate_noise_qualified_besr(&collapse_rep, [-20.0; 3], -20.0).passes);

        let huge_rep = evaluate_besr_from_band_energies([1.5e308; 3], [1.5e308; 3], [1.0e308; 3]);
        assert!(huge_rep.valid && (huge_rep.besr_lin - 0.2).abs() < 1.0e-12);

        let nan_rep = evaluate_besr_from_band_energies([f64::NAN, 1.0, 1.0], [0.0; 3], [0.0; 3]);
        assert!(!nan_rep.valid && nan_rep.besr_db.is_infinite());
    }

    #[test]
    fn test_intervals_noise_qualified_underflow_unexcited_and_straddle_branches() {
        assert!(!snr_below_neg_goal_db(1.0, 0.0, -20.0, 0.0));
        assert!(snr_below_neg_goal_db(0.0, 1.0, -20.0, 0.0));
        // Extreme goal triggers log10 fallback in `snr_below_neg_goal_db`.
        assert!(snr_below_neg_goal_db(1.0, 1.0, -4_000.0, 0.0));

        // Zero-energy all-zero report is invalid (`active_bands` all false), while zero error with zero denom is 0.0.
        let zero_rep = evaluate_besr_from_band_energies([0.0; 3], [0.0; 3], [0.0; 3]);
        assert!(!zero_rep.valid);
        assert_eq!(zero_rep.besr_lin, 0.0);
        assert!(zero_rep.besr_db == f64::NEG_INFINITY);
        assert!(!check_noise_qualified_besr_acceptance(&zero_rep, -20.0));

        // Noise-qualified band (SNR < -goal and R <= 10^0.1 * F) zeroes its band contribution.
        let qual_rep = evaluate_besr_from_band_energies(
            [1.0, 1.0, 0.01],
            [1.0e-5, 1.0e-5, 1.0e-3],
            [1.0e-6, 1.0e-6, 1.0e-3],
        );
        assert!(qual_rep.valid);
        let qual_eval = evaluate_noise_qualified_besr(&qual_rep, [-30.0; 3], -30.0);
        assert!(qual_eval.qualified_band_mask[2]);
        assert!(qual_eval.passes);
        assert!(check_noise_qualified_besr_acceptance(&qual_rep, -30.0));

        // Zero-error across all active bands -> `qualified_besr_db == -inf`.
        let exact_rep = evaluate_besr_from_band_energies([1.0; 3], [0.0; 3], [0.0; 3]);
        let exact_eval = evaluate_noise_qualified_besr(&exact_rep, [-20.0; 3], -20.0);
        assert_eq!(exact_eval.qualified_besr_db, f64::NEG_INFINITY);

        // Unexcited interval audit: R=0 -> Indeterminate, R_lo > 0 -> CertifiedFail.
        let unexc_indet = evaluate_joint_energy_interval_audit(
            [[0.0, 0.0]; 3],
            [[0.0, 0.0]; 3],
            [[0.0, 0.0]; 3],
            [-20.0; 3],
            -20.0,
        );
        assert_eq!(
            unexc_indet.decision,
            IntervalAuditDecision::IndeterminateRequiresQuieterCapture
        );
        let unexc_fail = evaluate_joint_energy_interval_audit(
            [[0.0, 0.0]; 3],
            [[1.0e-4, 1.0e-3]; 3],
            [[0.0, 0.0]; 3],
            [-20.0; 3],
            -20.0,
        );
        assert_eq!(unexc_fail.decision, IntervalAuditDecision::CertifiedFail);

        // Interval audit exercising `y_req` clamping (`f_lo > 0`, `r_hi <= q * f_lo`,
        // `!snr_below_neg_goal_db(y_hi, f_lo)`), `c_minus == 0`, and Indeterminate straddle.
        let y_req_pass = evaluate_joint_energy_interval_audit(
            [[1.0e-4, 1.0e6]; 3],
            [[1.0e-5, 1.1e-4]; 3],
            [[1.0e-4, 1.0e-3]; 3],
            [-30.0; 3],
            -30.0,
        );
        assert_eq!(y_req_pass.qualified_bounds_lin[0][0], 0.0);
        assert_eq!(y_req_pass.decision, IntervalAuditDecision::CertifiedPass);

        let straddle = evaluate_joint_energy_interval_audit(
            [[0.1, 1.0]; 3],
            [[0.0, 0.05]; 3],
            [[0.0, 1.0e-2]; 3],
            [-30.0; 3],
            -30.0,
        );
        assert_eq!(
            straddle.decision,
            IntervalAuditDecision::IndeterminateRequiresQuieterCapture
        );
    }
}
