//! Cross-stem JND monotonicity and scale-relative acceptance predicates for progressive
//! mode-matched `AFARS` upper-tier boosting (`ADR-0030`, `REQ-5.3`, `REQ-5.5`, `REQ-5.6`).

use dnam_vm::Tier;

use crate::perceptual::uatt::{UattTierSummary, is_uatt_pair_monotone};

/// Per-stem `Live 2x` and optional `Master 4x` `8-Domain UATT` summaries and RMS levels.
#[derive(Clone)]
pub(crate) struct StemModeScores {
    pub(crate) live: UattTierSummary,
    pub(crate) master: Option<UattTierSummary>,
    pub(crate) rms_db_live: f64,
    pub(crate) rms_db_master: Option<f64>,
}

/// Maximum allowed cross-mode `phase_lock_db` lag (`Master 4x - Live 2x`) inside `tier_boost`
/// convergence and acceptance checks, preserving `0.15 dB` headroom below `JND_PHASE_LOCK_DB`
/// (`0.25 dB`) across `Slot31` pure-gain scalings (`REQ-5.5`).
pub(super) const CROSS_MODE_PRO_PHASE_MARGIN_DB: f64 = 0.10;

/// Maximum per-tier RMS loudness step (`<= 0.045 dB`, below `REQ-5.5` `0.06 dB`).
const MAX_TIER_RMS_STEP_DB: f64 = 0.045;

/// Returns `true` iff `master_sum` clears cross-mode JND monotonicity against `live_sum` with
/// positive phase-lock headroom (`<= +0.10 dB`).
#[inline]
pub(crate) fn cross_mode_pro_margin_ok(
    live_sum: &UattTierSummary,
    master_sum: &UattTierSummary,
) -> bool {
    is_uatt_pair_monotone(live_sum, master_sum)
        && master_sum.domains.phase_lock_db
            <= live_sum.domains.phase_lock_db + CROSS_MODE_PRO_PHASE_MARGIN_DB
}

/// Checks strict JND non-regression (`is_uatt_pair_monotone` + non-regressing composite score +
/// `cross_mode_full_to_pro` + `REQ-5.5` loudness parity `<= 0.045 dB`) across EVERY evaluated stem.
pub(crate) fn all_stems_monotone_and_non_regressing(
    prev: &[StemModeScores],
    cand: &[StemModeScores],
    tier: Tier,
    is_stereo: bool,
) -> bool {
    if prev.len() != cand.len() {
        return false;
    }
    for (p, c) in prev.iter().zip(cand) {
        let p_live_sc = p.live.composite_score(is_stereo, false);
        let c_live_sc = c.live.composite_score(is_stereo, false);
        if c_live_sc > p_live_sc + 0.03 {
            return false;
        }
        if (c.rms_db_live - p.rms_db_live).abs() > MAX_TIER_RMS_STEP_DB {
            return false;
        }
        let enforce_live_jnd = matches!(tier, Tier::Full) || c.master.is_none();
        if enforce_live_jnd && !is_uatt_pair_monotone(&p.live, &c.live) {
            return false;
        }
        match (tier, p.master.as_ref(), c.master.as_ref()) {
            (Tier::Full, pm_opt, Some(cm)) => {
                let prev_cross_ok = pm_opt.is_none_or(|pm| cross_mode_pro_margin_ok(&p.live, pm));
                if prev_cross_ok {
                    if !cross_mode_pro_margin_ok(&c.live, cm) {
                        return false;
                    }
                } else if let Some(pm) = pm_opt {
                    let prev_gap = pm.domains.phase_lock_db - p.live.domains.phase_lock_db;
                    let cand_gap = cm.domains.phase_lock_db - c.live.domains.phase_lock_db;
                    if cand_gap > prev_gap + 0.02 {
                        return false;
                    }
                }
                if let Some(c_m_rms) = c.rms_db_master {
                    let rms_lim = p.rms_db_master.map_or(MAX_TIER_RMS_STEP_DB, |pm_rms| {
                        (pm_rms - p.rms_db_live).abs().max(MAX_TIER_RMS_STEP_DB) + 0.002
                    });
                    if (c_m_rms - c.rms_db_live).abs() > rms_lim {
                        return false;
                    }
                }
                if let Some(pm) = pm_opt
                    && (!is_uatt_pair_monotone(pm, cm)
                        || cm.composite_score(is_stereo, false)
                            > pm.composite_score(is_stereo, false) + 0.03)
                {
                    return false;
                }
            }
            (Tier::Pro, pm_opt, Some(cm)) => {
                if !is_uatt_pair_monotone(&p.live, cm) {
                    return false;
                }
                if let Some(c_m_rms) = c.rms_db_master {
                    let rms_lim = p.rms_db_master.map_or(MAX_TIER_RMS_STEP_DB, |pm_rms| {
                        (pm_rms - p.rms_db_live).abs().max(MAX_TIER_RMS_STEP_DB) + 0.002
                    });
                    if (c_m_rms - p.rms_db_live).abs() > rms_lim
                        || (c_m_rms - c.rms_db_live).abs() > rms_lim
                    {
                        return false;
                    }
                }
                if let Some(pm) = pm_opt
                    && (!is_uatt_pair_monotone(pm, cm)
                        || cm.composite_score(is_stereo, false)
                            > pm.composite_score(is_stereo, false) + 0.03)
                {
                    return false;
                }
            }
            (Tier::Ultra, Some(pm), Some(cm)) => {
                if !is_uatt_pair_monotone(pm, cm)
                    || cm.composite_score(is_stereo, false)
                        > pm.composite_score(is_stereo, false) + 0.03
                {
                    return false;
                }
                if let (Some(p_m_rms), Some(c_m_rms)) = (p.rms_db_master, c.rms_db_master) {
                    let live_lim =
                        (p_m_rms - p.rms_db_live).abs().max(MAX_TIER_RMS_STEP_DB) + 0.002;
                    if (c_m_rms - p_m_rms).abs() > MAX_TIER_RMS_STEP_DB
                        || (c_m_rms - c.rms_db_live).abs() > live_lim
                    {
                        return false;
                    }
                }
            }
            _ => {}
        }
    }
    true
}

/// Unified `ReferencePivot` acceptance predicate shared across Stage-B existing upper-tier deltas and
/// freshly boosted `tier_boost` candidates: accepts whenever a stem-monotone candidate either
/// unlocks the target tier's reference profile, resolves a `Full@Live2x -> Pro@Master4x`
/// cross-mode margin deficit, or reduces the mode-matched composite score by at least a
/// scale-relative `5%` step (`(0.05 * p_sc).clamp(1e-4, 0.01)`).
pub(crate) fn star_tier_boost_improves(
    prev: &StemModeScores,
    cand: &StemModeScores,
    tier: Tier,
    is_stereo: bool,
) -> bool {
    let (p_s, c_s) = match (tier, prev.master.as_ref(), cand.master.as_ref()) {
        (Tier::Pro | Tier::Ultra, Some(pm), Some(cm)) => (pm, cm),
        _ => (&prev.live, &cand.live),
    };
    let p_ref = UattTierSummary::from_domains(
        tier,
        p_s.domains.clone(),
        p_s.phase_coherence,
        p_s.env_repeat_db,
        is_stereo,
        false,
    )
    .meets_reference_profile;
    let c_ref = UattTierSummary::from_domains(
        tier,
        c_s.domains.clone(),
        c_s.phase_coherence,
        c_s.env_repeat_db,
        is_stereo,
        false,
    )
    .meets_reference_profile;
    let (prev_cross_ok, cand_cross_ok) = match (tier, prev.master.as_ref(), cand.master.as_ref()) {
        (Tier::Pro, Some(pm), Some(cm)) => (
            cross_mode_pro_margin_ok(&prev.live, pm),
            cross_mode_pro_margin_ok(&prev.live, cm),
        ),
        _ => (true, true),
    };
    let p_sc = p_s.composite_score(is_stereo, false);
    let c_sc = c_s.composite_score(is_stereo, false);
    let min_step = (0.05 * p_sc).clamp(1.0e-4, 0.01);
    (c_ref && !p_ref) || (cand_cross_ok && !prev_cross_ok) || c_sc < p_sc - min_step
}

#[cfg(test)]
mod tests {
    use crate::perceptual::uatt::UattDomainMetrics;

    use super::*;

    fn mk_sum(tier: Tier, phase_lock_db: f64, ltas_db: f64) -> UattTierSummary {
        let d = UattDomainMetrics {
            phase_lock_db,
            tone_ltas_db: ltas_db,
            ..UattDomainMetrics::default()
        };
        UattTierSummary::from_domains(tier, d, 0.99, 0.0, false, false)
    }

    #[test]
    fn test_star_tier_boost_accepts_pro_cross_mode_recovery_at_deep_minus52db_floor() {
        let prev = StemModeScores {
            live: mk_sum(Tier::Full, -52.15, 0.015),
            master: Some(mk_sum(Tier::Full, -51.85, 0.016)),
            rms_db_live: -14.0,
            rms_db_master: Some(-14.0),
        };
        let cand = StemModeScores {
            live: mk_sum(Tier::Pro, -51.85, 0.015),
            master: Some(mk_sum(Tier::Pro, -52.25, 0.015)),
            rms_db_live: -14.0,
            rms_db_master: Some(-14.0),
        };
        assert!(all_stems_monotone_and_non_regressing(
            core::slice::from_ref(&prev),
            core::slice::from_ref(&cand),
            Tier::Pro,
            false,
        ));
        assert!(
            star_tier_boost_improves(&prev, &cand, Tier::Pro, false),
            "Pro boost closing -51.85 -> -52.25 dB cross-mode lag must be accepted"
        );

        // Pre-existing cross-mode lag (+1.2 dB) must not veto an improving Full candidate
        // that shrinks the gap without regressing either mode, while Pro requires full
        // cross-mode JND monotonicity against `Full@Live2x`.
        let lagged_prev = StemModeScores {
            live: mk_sum(Tier::Lite, -46.0, 0.15),
            master: Some(mk_sum(Tier::Lite, -44.8, 0.22)),
            rms_db_live: -14.0,
            rms_db_master: Some(-14.0),
        };
        let improving_full = StemModeScores {
            live: mk_sum(Tier::Full, -46.5, 0.14),
            master: Some(mk_sum(Tier::Full, -45.5, 0.17)),
            rms_db_live: -14.0,
            rms_db_master: Some(-14.0),
        };
        assert!(all_stems_monotone_and_non_regressing(
            core::slice::from_ref(&lagged_prev),
            core::slice::from_ref(&improving_full),
            Tier::Full,
            false,
        ));
        let widening_full = StemModeScores {
            live: mk_sum(Tier::Full, -46.5, 0.14),
            master: Some(mk_sum(Tier::Full, -44.8, 0.22)),
            rms_db_live: -14.0,
            rms_db_master: Some(-14.0),
        };
        assert!(!all_stems_monotone_and_non_regressing(
            core::slice::from_ref(&lagged_prev),
            core::slice::from_ref(&widening_full),
            Tier::Full,
            false,
        ));
    }
}
