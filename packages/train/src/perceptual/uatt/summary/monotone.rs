//! Adjacent-tier `8-Domain UATT` monotonicity verification (`ref[qual.tiers.benchmark-matrix]`,
//! `ref[qual.tiers.stratification]`).

use dnam_vm::Tier;

use super::UattSummary;

/// Sub-`1e-4 dB` float and `fp16` wire-rounding tolerance for adjacent-tier monotonicity checks.
pub const MONOTONE_PAIR_ROUNDING_TOL: f64 = 1.0e-4;
const _: () = assert!(MONOTONE_PAIR_ROUNDING_TOL > 0.0 && MONOTONE_PAIR_ROUNDING_TOL <= 1.0e-4);

/// Checks adjacent-tier monotone non-regression (`hi <= lo + 1e-4`) across UATT core fidelity
/// metrics (`PhaseLock_dB` when coherent, `LTAS_max`, `Tone_ZMax`, `Dyn_env`, `Harm_Fine`, and
/// `Skew`), rejecting any `NaN` unconditionally (`ref[qual.tiers.benchmark-matrix]`).
#[must_use]
pub fn is_uatt_pair_monotone(lo: &UattSummary, hi: &UattSummary) -> bool {
    let l = &lo.domains;
    let h = &hi.domains;
    let vals = [
        l.tone_ltas_db,
        h.tone_ltas_db,
        l.tone_zmax_db,
        h.tone_zmax_db,
        l.dyn_env_db,
        h.dyn_env_db,
        l.harm_fine_db,
        h.harm_fine_db,
        l.skew_amp_err,
        h.skew_amp_err,
        l.skew_slope_err,
        h.skew_slope_err,
        l.phase_lock_db,
        h.phase_lock_db,
    ];
    if vals.iter().any(|v| v.is_nan()) {
        return false;
    }
    let tol = MONOTONE_PAIR_ROUNDING_TOL;
    h.tone_ltas_db <= l.tone_ltas_db + tol
        && h.tone_zmax_db <= l.tone_zmax_db + tol
        && h.dyn_env_db <= l.dyn_env_db + tol
        && h.harm_fine_db <= l.harm_fine_db + tol
        && h.skew_amp_err <= l.skew_amp_err + tol
        && h.skew_slope_err <= l.skew_slope_err + tol
        && h.phase_lock_db <= l.phase_lock_db + tol
}

/// Checks zero-slack 4-tier monotonicity (`Lite -> Full -> Pro -> Ultra`) across [`UattSummary`].
#[must_use]
pub fn check_uatt_adjacent_monotone(summaries: &[UattSummary; 4]) -> bool {
    const EXPECTED: [Tier; 4] = [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra];
    for (idx, s) in summaries.iter().enumerate() {
        if s.tier != EXPECTED[idx] {
            return false;
        }
    }
    (0..3).all(|i| is_uatt_pair_monotone(&summaries[i], &summaries[i + 1]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perceptual::uatt::domains::UattDomainMetrics;

    #[test]
    fn test_uatt_adjacent_monotone_baseline() {
        let tiers = [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra];
        let sums: [UattSummary; 4] = core::array::from_fn(|i| {
            let d = UattDomainMetrics {
                tone_ltas_db: 0.5 - 0.1 * (i as f64),
                phase_lock_db: -20.0 - 5.0 * (i as f64),
                ..UattDomainMetrics::default()
            };
            UattSummary::from_domains(tiers[i], d, 1.0, 0.0, true, false)
        });
        assert!(check_uatt_adjacent_monotone(&sums));

        // Sub-1e-4 float/fp16 rounding micro-deltas pass without triggering cascade collapse.
        let mut micro_delta = sums.clone();
        micro_delta[1].domains.harm_fine_db = micro_delta[0].domains.harm_fine_db + 2.0e-5;
        micro_delta[1].domains.tone_ltas_db = micro_delta[0].domains.tone_ltas_db + 1.0e-5;
        assert!(is_uatt_pair_monotone(&micro_delta[0], &micro_delta[1]));

        // Real regressions (> 1e-4 dB) still fail cleanly.
        let mut real_reg = sums.clone();
        real_reg[1].domains.tone_ltas_db = real_reg[0].domains.tone_ltas_db + 0.05;
        assert!(!is_uatt_pair_monotone(&real_reg[0], &real_reg[1]));

        let mut bad_skew_amp = sums.clone();
        bad_skew_amp[1].domains.skew_amp_err = bad_skew_amp[0].domains.skew_amp_err + 0.05;
        assert!(!is_uatt_pair_monotone(&bad_skew_amp[0], &bad_skew_amp[1]));
        assert!(!check_uatt_adjacent_monotone(&bad_skew_amp));

        let mut bad_skew_slope = sums.clone();
        bad_skew_slope[1].domains.skew_slope_err = bad_skew_slope[0].domains.skew_slope_err + 0.10;
        assert!(!is_uatt_pair_monotone(
            &bad_skew_slope[0],
            &bad_skew_slope[1]
        ));

        let mut nan_skew = sums;
        nan_skew[1].domains.skew_amp_err = f64::NAN;
        assert!(!is_uatt_pair_monotone(&nan_skew[0], &nan_skew[1]));
        nan_skew[1].domains.skew_amp_err = 0.0;
        nan_skew[0].domains.skew_slope_err = f64::NAN;
        assert!(!is_uatt_pair_monotone(&nan_skew[0], &nan_skew[1]));
    }
}
