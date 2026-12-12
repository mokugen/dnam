//! Adjacent-tier `8-Domain UATT` composite psychoacoustic scoring (`UattScore`), coherence-gated
//! `PhaseLock_dB` evaluation, and perceptual-JND monotonicity verification
//! (`ADR-0030`, `REQ-2.1`–`REQ-2.5`, `REQ-5.1`–`REQ-5.2`, `ref[qual.tiers.benchmark-matrix]`,
//! `ref[qual.tiers.stratification]`).

use dnam_vm::Tier;

use super::{UattSummary, UattThresholds, is_phase_coherent};
use crate::perceptual::uatt::domains::UattDomainMetrics;

/// Sub-`1e-4 dB` float and `fp16` wire-rounding tolerance for composite `UattScore` non-regression
/// and regression detection on adjacent-tier monotonicity checks.
pub const MONOTONE_PAIR_ROUNDING_TOL: f64 = 1.0e-4;

/// Perceptual-JND regression guard for Domain 1a `tone_ltas_db` in dB
/// (`ref[qual.tiers.stratification]`).
pub const JND_TONE_LTAS_DB: f64 = 0.05;

/// Perceptual-JND regression guard for Domain 1b `tone_zmax_db` in dB
/// (`ref[qual.tiers.stratification]`).
pub const JND_TONE_ZMAX_DB: f64 = 0.10;

/// Perceptual-JND regression guard for coherent Domain 7 `phase_lock_db` in dB
/// (`ref[qual.tiers.stratification]`).
pub const JND_PHASE_LOCK_DB: f64 = 0.25;

/// Perceptual-JND regression guard for Domain 3a `dyn_env_db` in dB
/// (`ref[qual.tiers.stratification]`).
pub const JND_DYN_ENV_DB: f64 = 0.05;

/// Perceptual-JND regression guard for Domain 3b `crest_err_db` in dB
/// (`ref[qual.tiers.stratification]`).
pub const JND_CREST_ERR_DB: f64 = 0.05;

/// Perceptual-JND regression guard for Domain 2a `harm_fine_db` in dB
/// (`ref[qual.tiers.stratification]`).
pub const JND_HARM_FINE_DB: f64 = 0.03;

/// Perceptual-JND regression guard for Domain 2b `skew_amp_err`
/// (`ref[qual.tiers.stratification]`).
pub const JND_SKEW_AMP_ERR: f64 = 0.03;

/// Perceptual-JND regression guard for Domain 2b `skew_slope_err`
/// (`ref[qual.tiers.stratification]`).
pub const JND_SKEW_SLOPE_ERR: f64 = 0.03;

/// Perceptual-JND regression guard for Domain 5c `spin_2d_db`
/// (`ref[qual.tiers.stratification]`).
pub const JND_SPIN_2D_DB: f64 = 0.03;

/// Perceptual-JND regression guard for Domain 8 (`subsonic_db`, `alias_zwicker_db`,
/// `ultrasonic_db`) in dB (`ref[qual.tiers.stratification]`).
pub const JND_ARTIFACTS_DB: f64 = 0.25;

/// Canonical `Ultra`-tier ceilings used as the tier-invariant normalization scale for
/// [`UattSummary::composite_score`] so identical renders across tiers yield identical scores.
const COMPOSITE_REF_CEILINGS: UattThresholds = UattThresholds::for_tier(Tier::Ultra);

/// Holdout Domain 1a `LTAS` relaxation multiplier matching [`UattSummary::from_domains`].
const HOLDOUT_LTAS_SCALE: f64 = 1.5;

/// Amplitude-ratio dB divisor (`20 dB/decade`) mapping coherent `PhaseLock_dB` to linear
/// ceiling-normalized units (`1.0` at the `Ultra` ceiling).
const PHASE_LOCK_AMPLITUDE_DB_DIVISOR: f64 = 20.0;

const _: () = {
    let u = COMPOSITE_REF_CEILINGS;
    assert!(MONOTONE_PAIR_ROUNDING_TOL > 0.0 && MONOTONE_PAIR_ROUNDING_TOL <= 1.0e-4);
    assert!(JND_TONE_LTAS_DB > MONOTONE_PAIR_ROUNDING_TOL && JND_TONE_LTAS_DB < u.ltas_max_db);
    assert!(JND_TONE_ZMAX_DB > MONOTONE_PAIR_ROUNDING_TOL && JND_TONE_ZMAX_DB < u.zone_worst_db);
    assert!(JND_PHASE_LOCK_DB > MONOTONE_PAIR_ROUNDING_TOL && JND_PHASE_LOCK_DB <= 0.50);
    assert!(JND_DYN_ENV_DB > MONOTONE_PAIR_ROUNDING_TOL && JND_DYN_ENV_DB < u.dyn_env_db);
    assert!(JND_CREST_ERR_DB > MONOTONE_PAIR_ROUNDING_TOL && JND_CREST_ERR_DB < u.crest_err_db);
    assert!(JND_HARM_FINE_DB > MONOTONE_PAIR_ROUNDING_TOL && JND_HARM_FINE_DB < u.harm_fine_db);
    assert!(JND_SKEW_AMP_ERR > MONOTONE_PAIR_ROUNDING_TOL && JND_SKEW_AMP_ERR < u.skew_amp_err);
    assert!(
        JND_SKEW_SLOPE_ERR > MONOTONE_PAIR_ROUNDING_TOL && JND_SKEW_SLOPE_ERR < u.skew_slope_err
    );
    assert!(JND_SPIN_2D_DB > MONOTONE_PAIR_ROUNDING_TOL && JND_SPIN_2D_DB < u.spin_2d_db);
    assert!(JND_ARTIFACTS_DB > MONOTONE_PAIR_ROUNDING_TOL && JND_ARTIFACTS_DB < u.artifacts_db);
    assert!(HOLDOUT_LTAS_SCALE > 1.0 && PHASE_LOCK_AMPLITUDE_DB_DIVISOR == 20.0);
};

/// Returns `true` iff every scalar telemetry field in `d` is finite (rejecting `NaN` and `±inf`).
#[inline]
#[must_use]
fn all_telemetry_finite(d: &UattDomainMetrics) -> bool {
    d.tone_ltas_db.is_finite()
        && d.tone_zmax_db.is_finite()
        && d.tone_zones.iter().all(|v| v.is_finite())
        && d.worst_erb_hz.is_finite()
        && d.harm_fine_db.is_finite()
        && d.skew_amp_err.is_finite()
        && d.skew_slope_err.is_finite()
        && d.dyn_env_db.is_finite()
        && d.crest_err_db.is_finite()
        && d.am_slow_db.is_finite()
        && d.am_rough_db.is_finite()
        && d.am_skew_bisp.is_finite()
        && d.fm_vib_cents.is_finite()
        && d.fm_detune_cents.is_finite()
        && d.spin_2d_db.is_finite()
        && d.stereo_ic_err.is_finite()
        && d.stereo_tail_ic_err.is_finite()
        && d.stereo_ipd_err.is_finite()
        && d.stereo_ild_stat_db.is_finite()
        && d.stereo_ild_mod_db.is_finite()
        && d.phase_lock_db.is_finite()
        && d.macro_phase_lock_db.iter().all(|v| v.is_finite())
        && d.subsonic_db.is_finite()
        && d.alias_zwicker_db.is_finite()
        && d.alias_peak_hz.is_finite()
        && d.ultrasonic_db.is_finite()
}

/// Returns `true` iff `hi` did not regress past `hi_ceil` on a domain where `lo` satisfied
/// `lo_ceil`.
#[inline]
#[must_use]
fn domain_has_no_new_ceiling_breach(lo_val: f64, hi_val: f64, lo_ceil: f64, hi_ceil: f64) -> bool {
    !(lo_val <= lo_ceil && hi_val > lo_val + MONOTONE_PAIR_ROUNDING_TOL && hi_val > hi_ceil)
}

/// Checks Invariant 1 (`No New Ceiling Breach`) across all active domains on `(lo -> hi)`.
#[must_use]
fn has_no_new_ceiling_breach(lo: &UattSummary, hi: &UattSummary, coherent: bool) -> bool {
    let l = &lo.domains;
    let h = &hi.domains;
    let tl = UattThresholds::for_tier(lo.tier);
    let th = UattThresholds::for_tier(hi.tier);
    let pairs = [
        (
            l.tone_ltas_db,
            h.tone_ltas_db,
            tl.ltas_max_db,
            th.ltas_max_db,
        ),
        (
            l.tone_zmax_db,
            h.tone_zmax_db,
            tl.zone_worst_db,
            th.zone_worst_db,
        ),
        (
            l.harm_fine_db,
            h.harm_fine_db,
            tl.harm_fine_db,
            th.harm_fine_db,
        ),
        (
            l.skew_amp_err,
            h.skew_amp_err,
            tl.skew_amp_err,
            th.skew_amp_err,
        ),
        (
            l.skew_slope_err,
            h.skew_slope_err,
            tl.skew_slope_err,
            th.skew_slope_err,
        ),
        (l.dyn_env_db, h.dyn_env_db, tl.dyn_env_db, th.dyn_env_db),
        (
            l.crest_err_db,
            h.crest_err_db,
            tl.crest_err_db,
            th.crest_err_db,
        ),
        (l.am_slow_db, h.am_slow_db, tl.am_mod_db, th.am_mod_db),
        (l.am_rough_db, h.am_rough_db, tl.am_mod_db, th.am_mod_db),
        (l.fm_vib_cents, h.fm_vib_cents, tl.fm_cents, th.fm_cents),
        (
            l.fm_detune_cents,
            h.fm_detune_cents,
            tl.fm_cents,
            th.fm_cents,
        ),
        (l.spin_2d_db, h.spin_2d_db, tl.spin_2d_db, th.spin_2d_db),
        (l.stereo_ic_err, h.stereo_ic_err, tl.ic_err, th.ic_err),
        (
            l.stereo_tail_ic_err,
            h.stereo_tail_ic_err,
            tl.ic_err,
            th.ic_err,
        ),
        (l.stereo_ipd_err, h.stereo_ipd_err, tl.ipd_err, th.ipd_err),
        (
            l.stereo_ild_stat_db,
            h.stereo_ild_stat_db,
            tl.ild_db,
            th.ild_db,
        ),
        (
            l.stereo_ild_mod_db,
            h.stereo_ild_mod_db,
            tl.ild_db,
            th.ild_db,
        ),
        (
            l.subsonic_db,
            h.subsonic_db,
            tl.artifacts_db,
            th.artifacts_db,
        ),
        (
            l.alias_zwicker_db,
            h.alias_zwicker_db,
            tl.artifacts_db,
            th.artifacts_db,
        ),
        (
            l.ultrasonic_db,
            h.ultrasonic_db,
            tl.artifacts_db,
            th.artifacts_db,
        ),
    ];
    let base_ok = pairs
        .iter()
        .all(|&(lv, hv, lc, hc)| domain_has_no_new_ceiling_breach(lv, hv, lc, hc));
    let phase_ok = !coherent
        || domain_has_no_new_ceiling_breach(
            l.phase_lock_db,
            h.phase_lock_db,
            tl.phase_lock_db,
            th.phase_lock_db,
        );
    base_ok && phase_ok
}

/// Checks Invariant 3 (`Perceptual-JND Per-Domain Guard`) across all guarded domains on `(lo -> hi)`.
#[must_use]
fn within_jnd_regression_bounds(lo: &UattSummary, hi: &UattSummary, coherent: bool) -> bool {
    let l = &lo.domains;
    let h = &hi.domains;
    h.tone_ltas_db <= l.tone_ltas_db + JND_TONE_LTAS_DB
        && h.tone_zmax_db <= l.tone_zmax_db + JND_TONE_ZMAX_DB
        && (!coherent || h.phase_lock_db <= l.phase_lock_db + JND_PHASE_LOCK_DB)
        && h.dyn_env_db <= l.dyn_env_db + JND_DYN_ENV_DB
        && h.crest_err_db <= l.crest_err_db + JND_CREST_ERR_DB
        && h.harm_fine_db <= l.harm_fine_db + JND_HARM_FINE_DB
        && h.skew_amp_err <= l.skew_amp_err + JND_SKEW_AMP_ERR
        && h.skew_slope_err <= l.skew_slope_err + JND_SKEW_SLOPE_ERR
        && h.spin_2d_db <= l.spin_2d_db + JND_SPIN_2D_DB
        && h.subsonic_db <= l.subsonic_db + JND_ARTIFACTS_DB
        && h.alias_zwicker_db <= l.alias_zwicker_db + JND_ARTIFACTS_DB
        && h.ultrasonic_db <= l.ultrasonic_db + JND_ARTIFACTS_DB
}

impl UattSummary {
    /// Computes the deterministic, tier-invariant, ceiling-normalized composite psychoacoustic
    /// `UattScore` (`>= 0.0`, failing closed to `f64::INFINITY` on any `NaN` or `±inf` input;
    /// `ref[qual.tiers.stratification]`).
    ///
    /// Every active domain is normalized by its canonical `Tier::Ultra` ceiling (`1.0` at the
    /// `Ultra` ceiling, `0.0` at zero residual), with coherent Domain 7 `phase_lock_db` mapped on
    /// the linear amplitude-ratio scale `10^((phase_lock_db - phase_ceil) / 20)` strictly when
    /// [`is_phase_coherent`] holds.
    #[must_use]
    pub fn composite_score(&self, is_stereo: bool, is_holdout: bool) -> f64 {
        if !self.phase_coherence.is_finite()
            || !self.env_repeat_db.is_finite()
            || !all_telemetry_finite(&self.domains)
        {
            return f64::INFINITY;
        }
        let d = &self.domains;
        let r = COMPOSITE_REF_CEILINGS;
        let ltas_ceil = if is_holdout {
            HOLDOUT_LTAS_SCALE * r.ltas_max_db
        } else {
            r.ltas_max_db
        };
        let phase_ceil = if is_holdout {
            r.phase_lock_holdout_db
        } else {
            r.phase_lock_db
        };

        let mut sum = d.tone_ltas_db.max(0.0) / ltas_ceil
            + d.tone_zmax_db.max(0.0) / r.zone_worst_db
            + d.harm_fine_db.max(0.0) / r.harm_fine_db
            + d.skew_amp_err.max(0.0) / r.skew_amp_err
            + d.skew_slope_err.max(0.0) / r.skew_slope_err
            + d.dyn_env_db.max(0.0) / r.dyn_env_db
            + d.crest_err_db.max(0.0) / r.crest_err_db
            + d.am_slow_db.max(0.0) / r.am_mod_db
            + d.am_rough_db.max(0.0) / r.am_mod_db
            + d.fm_vib_cents.max(0.0) / r.fm_cents
            + d.fm_detune_cents.max(0.0) / r.fm_cents
            + d.spin_2d_db.max(0.0) / r.spin_2d_db
            + d.subsonic_db.max(0.0) / r.artifacts_db
            + d.alias_zwicker_db.max(0.0) / r.artifacts_db
            + d.ultrasonic_db.max(0.0) / r.artifacts_db;
        let mut count = 15_u32;

        if is_stereo {
            sum += d.stereo_ic_err.max(0.0) / r.ic_err
                + d.stereo_tail_ic_err.max(0.0) / r.ic_err
                + d.stereo_ipd_err.max(0.0) / r.ipd_err
                + d.stereo_ild_stat_db.max(0.0) / r.ild_db
                + d.stereo_ild_mod_db.max(0.0) / r.ild_db;
            count += 5;
        }
        if is_phase_coherent(self.phase_coherence) {
            let phase_ratio =
                10.0_f64.powf((d.phase_lock_db - phase_ceil) / PHASE_LOCK_AMPLITUDE_DB_DIVISOR);
            sum += phase_ratio;
            count += 1;
        }

        let score = sum / f64::from(count);
        if score.is_finite() {
            score.max(0.0)
        } else {
            f64::INFINITY
        }
    }
}

/// Checks adjacent-tier monotonicity (`lo -> hi`) via three conjunctive invariants
/// (`ref[qual.tiers.benchmark-matrix]`, `ref[qual.tiers.stratification]`):
///
/// 1. **No New Ceiling Breach:** Active domains satisfying `lo`'s tier ceiling do not regress past
///    `hi`'s tier ceiling.
/// 2. **Strict Composite Non-Regression:** `hi.composite_score(true, false) <= lo.composite_score(true, false) + MONOTONE_PAIR_ROUNDING_TOL`.
/// 3. **Perceptual-JND Per-Domain Guard:** Every guarded domain stays within `hi_d <= lo_d + eps_JND,d`,
///    with `phase_lock_db` enforced strictly when `is_phase_coherent(lo.phase_coherence) && is_phase_coherent(hi.phase_coherence)`.
///
/// Any `NaN` or `±inf` telemetry value fails closed (`false`).
#[must_use]
pub fn is_uatt_pair_monotone(lo: &UattSummary, hi: &UattSummary) -> bool {
    if !lo.phase_coherence.is_finite()
        || !hi.phase_coherence.is_finite()
        || !lo.env_repeat_db.is_finite()
        || !hi.env_repeat_db.is_finite()
        || !all_telemetry_finite(&lo.domains)
        || !all_telemetry_finite(&hi.domains)
    {
        return false;
    }

    let coherent = is_phase_coherent(lo.phase_coherence) && is_phase_coherent(hi.phase_coherence);
    if !has_no_new_ceiling_breach(lo, hi, coherent) {
        return false;
    }

    let lo_score = lo.composite_score(true, false);
    let hi_score = hi.composite_score(true, false);
    if !lo_score.is_finite()
        || !hi_score.is_finite()
        || hi_score > lo_score + MONOTONE_PAIR_ROUNDING_TOL
    {
        return false;
    }

    within_jnd_regression_bounds(lo, hi, coherent)
}

/// Checks 4-tier adjacent monotonicity (`Lite -> Full -> Pro -> Ultra`) across [`UattSummary`].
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
    use crate::perceptual::uatt::summary::PHASE_COHERENCE_COHERENT_MIN;

    fn make_summary(tier: Tier, domains: UattDomainMetrics, phase_coherence: f64) -> UattSummary {
        UattSummary::from_domains(tier, domains, phase_coherence, 0.0, true, false)
    }

    // verify[qual.tiers.stratification]
    #[test]
    fn test_uatt_composite_score_and_jnd_monotonicity() {
        // 1. Composite score normalization: zero residuals ~ 0, exact Ultra ceilings == 1.0,
        //    and identical metrics across tiers yield identical scores.
        let zero = make_summary(Tier::Ultra, UattDomainMetrics::default(), 0.0);
        assert_eq!(zero.composite_score(true, false), 0.0);
        assert_eq!(zero.composite_score(false, false), 0.0);

        let u = UattThresholds::for_tier(Tier::Ultra);
        let at_ultra = UattDomainMetrics {
            tone_ltas_db: u.ltas_max_db,
            tone_zmax_db: u.zone_worst_db,
            harm_fine_db: u.harm_fine_db,
            skew_amp_err: u.skew_amp_err,
            skew_slope_err: u.skew_slope_err,
            dyn_env_db: u.dyn_env_db,
            crest_err_db: u.crest_err_db,
            am_slow_db: u.am_mod_db,
            am_rough_db: u.am_mod_db,
            fm_vib_cents: u.fm_cents,
            fm_detune_cents: u.fm_cents,
            spin_2d_db: u.spin_2d_db,
            stereo_ic_err: u.ic_err,
            stereo_tail_ic_err: u.ic_err,
            stereo_ipd_err: u.ipd_err,
            stereo_ild_stat_db: u.ild_db,
            stereo_ild_mod_db: u.ild_db,
            phase_lock_db: u.phase_lock_db,
            subsonic_db: u.artifacts_db,
            alias_zwicker_db: u.artifacts_db,
            ultrasonic_db: u.artifacts_db,
            ..UattDomainMetrics::default()
        };
        let s_lite = make_summary(Tier::Lite, at_ultra.clone(), 1.0);
        let s_ultra = make_summary(Tier::Ultra, at_ultra, 1.0);
        assert!((s_ultra.composite_score(true, false) - 1.0).abs() < 1.0e-12);
        assert!((s_ultra.composite_score(false, false) - 1.0).abs() < 1.0e-12);
        assert_eq!(
            s_lite.composite_score(true, false),
            s_ultra.composite_score(true, false)
        );
        assert!(s_ultra.composite_score(true, true) < s_ultra.composite_score(true, false));

        // 2. Coherent pair where composite UattScore improves strongly (PhaseLock -2.29 dB,
        //    Tone_ZMax -0.448 dB) while LTAS shifts by +0.023 dB (<= 0.05 dB JND, within Ultra
        //    ceiling) passes cleanly.
        let pro_d = UattDomainMetrics {
            tone_ltas_db: 0.070,
            tone_zmax_db: 1.261,
            phase_lock_db: -30.10,
            ..UattDomainMetrics::default()
        };
        let ultra_d = UattDomainMetrics {
            tone_ltas_db: 0.093,
            tone_zmax_db: 0.813,
            phase_lock_db: -32.39,
            ..UattDomainMetrics::default()
        };
        let s_pro = make_summary(Tier::Pro, pro_d, 0.95);
        let s_ult = make_summary(Tier::Ultra, ultra_d, 0.95);
        assert!(s_ult.composite_score(true, false) < s_pro.composite_score(true, false));
        assert!(is_uatt_pair_monotone(&s_pro, &s_ult));

        // 3. Same sub-JND LTAS shift fails closed if it breaches Ultra's 0.10 dB ceiling when
        //    Pro satisfied Pro's 0.15 dB ceiling (Invariant 1: No New Ceiling Breach).
        let mut breach_pro = s_pro.clone();
        let mut breach_ult = s_ult.clone();
        breach_pro.domains.tone_ltas_db = 0.090;
        breach_ult.domains.tone_ltas_db = 0.113;
        assert!(!is_uatt_pair_monotone(&breach_pro, &breach_ult));

        // 4. Composite UattScore worsening fails closed even when every per-domain shift is within
        //    its JND floor (Invariant 2: Strict Composite Non-Regression).
        let mut worsen_ult = s_pro.clone();
        worsen_ult.tier = Tier::Ultra;
        worsen_ult.domains.tone_ltas_db = s_pro.domains.tone_ltas_db + 0.02;
        assert!(worsen_ult.composite_score(true, false) > s_pro.composite_score(true, false));
        assert!(!is_uatt_pair_monotone(&s_pro, &worsen_ult));

        // 5. Any single domain regressing past eps_JND,d fails closed even when composite score
        //    improves strongly (Invariant 3: Perceptual-JND Guard).
        let mut over_jnd_ltas = s_ult.clone();
        over_jnd_ltas.domains.tone_ltas_db = s_pro.domains.tone_ltas_db + JND_TONE_LTAS_DB + 0.005;
        assert!(over_jnd_ltas.composite_score(true, false) < s_pro.composite_score(true, false));
        assert!(!is_uatt_pair_monotone(&s_pro, &over_jnd_ltas));

        let mut over_jnd_phase = s_ult.clone();
        over_jnd_phase.domains.tone_zmax_db = 0.10;
        over_jnd_phase.domains.phase_lock_db =
            s_pro.domains.phase_lock_db + JND_PHASE_LOCK_DB + 0.05;
        assert!(over_jnd_phase.composite_score(true, false) < s_pro.composite_score(true, false));
        assert!(!is_uatt_pair_monotone(&s_pro, &over_jnd_phase));

        let mut over_jnd_dyn = s_ult.clone();
        over_jnd_dyn.domains.dyn_env_db = s_pro.domains.dyn_env_db + JND_DYN_ENV_DB + 0.01;
        assert!(!is_uatt_pair_monotone(&s_pro, &over_jnd_dyn));

        let mut over_jnd_crest = s_ult.clone();
        over_jnd_crest.domains.crest_err_db = s_pro.domains.crest_err_db + JND_CREST_ERR_DB + 0.01;
        assert!(!is_uatt_pair_monotone(&s_pro, &over_jnd_crest));

        let mut over_jnd_harm = s_ult.clone();
        over_jnd_harm.domains.harm_fine_db = s_pro.domains.harm_fine_db + JND_HARM_FINE_DB + 0.01;
        assert!(!is_uatt_pair_monotone(&s_pro, &over_jnd_harm));

        let mut over_jnd_spin = s_ult.clone();
        over_jnd_spin.domains.spin_2d_db = s_pro.domains.spin_2d_db + JND_SPIN_2D_DB + 0.01;
        assert!(!is_uatt_pair_monotone(&s_pro, &over_jnd_spin));

        let mut over_jnd_oob = s_ult;
        over_jnd_oob.domains.alias_zwicker_db =
            s_pro.domains.alias_zwicker_db + JND_ARTIFACTS_DB + 0.05;
        assert!(!is_uatt_pair_monotone(&s_pro, &over_jnd_oob));
    }

    #[test]
    fn test_uatt_incoherent_phase_lock_ignored_while_other_domains_enforced() {
        // Phase-incoherent pair (gamma_phase^2 <= 0.15) ignores PhaseLock_dB jitter completely.
        let lo_d = UattDomainMetrics {
            tone_ltas_db: 0.30,
            tone_zmax_db: 0.60,
            dyn_env_db: 0.80,
            phase_lock_db: -3.50,
            ..UattDomainMetrics::default()
        };
        let hi_d = UattDomainMetrics {
            tone_ltas_db: 0.25,
            tone_zmax_db: 0.50,
            dyn_env_db: 0.70,
            phase_lock_db: -1.10, // +2.4 dB meaningless incoherent jitter
            ..UattDomainMetrics::default()
        };
        let lo = make_summary(Tier::Full, lo_d, PHASE_COHERENCE_COHERENT_MIN);
        let hi = make_summary(Tier::Pro, hi_d, 0.08);
        assert!(is_uatt_pair_monotone(&lo, &hi));

        // Same pair still rejects real envelope or tone regressions.
        let mut bad_env = hi.clone();
        bad_env.domains.dyn_env_db = lo.domains.dyn_env_db + JND_DYN_ENV_DB + 0.05;
        assert!(!is_uatt_pair_monotone(&lo, &bad_env));

        let mut bad_tone = hi.clone();
        bad_tone.domains.tone_ltas_db = lo.domains.tone_ltas_db + JND_TONE_LTAS_DB + 0.05;
        assert!(!is_uatt_pair_monotone(&lo, &bad_tone));

        // NaN or ±inf in phase_lock_db still fails closed even when incoherent.
        let mut nan_phase = hi;
        nan_phase.domains.phase_lock_db = f64::NAN;
        assert!(!is_uatt_pair_monotone(&lo, &nan_phase));
        assert!(nan_phase.composite_score(true, false).is_infinite());
    }

    #[test]
    fn test_uatt_adjacent_monotone_baseline_and_non_finite_fail_closed() {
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

        // Wrong tier order fails closed.
        let mut wrong_order = sums.clone();
        wrong_order[1].tier = Tier::Pro;
        assert!(!check_uatt_adjacent_monotone(&wrong_order));

        // Sub-1e-4 float/fp16 rounding micro-deltas pass without triggering cascade collapse.
        let mut micro_delta = sums.clone();
        micro_delta[1].domains.harm_fine_db = micro_delta[0].domains.harm_fine_db + 2.0e-5;
        micro_delta[1].domains.tone_ltas_db = micro_delta[0].domains.tone_ltas_db + 1.0e-5;
        assert!(is_uatt_pair_monotone(&micro_delta[0], &micro_delta[1]));

        // Ceiling-breaching regression fails cleanly.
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

        // NaN and ±inf inputs fail closed across telemetry, phase_coherence, and env_repeat_db.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut s_nan = sums.clone();
            s_nan[1].domains.skew_amp_err = bad;
            assert!(!is_uatt_pair_monotone(&s_nan[0], &s_nan[1]));
            assert!(s_nan[1].composite_score(true, false).is_infinite());

            let mut s_coh = sums.clone();
            s_coh[0].phase_coherence = bad;
            assert!(!is_uatt_pair_monotone(&s_coh[0], &s_coh[1]));
            assert!(s_coh[0].composite_score(true, false).is_infinite());

            let mut s_rep = sums.clone();
            s_rep[1].env_repeat_db = bad;
            assert!(!is_uatt_pair_monotone(&s_rep[0], &s_rep[1]));
            assert!(s_rep[1].composite_score(true, false).is_infinite());
        }

        // Finite phase_lock_db large enough to overflow 10^((db - ceil)/20) also fails closed.
        let mut overflow_phase = sums[1].clone();
        overflow_phase.domains.phase_lock_db = 1.0e5;
        assert!(overflow_phase.composite_score(true, false).is_infinite());
        assert!(!is_uatt_pair_monotone(&sums[0], &overflow_phase));
    }
}
