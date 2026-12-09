//! Smooth, outer-block-frozen `Arena 0` active control-lane leverage anchor (`L_ctrl-anchor`)
//! discovered by `#7` Contrastive `FiLM` and propagated across `Phase 2B -> Phase 2C -> Pass 3 -> Phase 2D`
//! (`ADR-0029` Pillar 5).

use crate::control::adjoint::divergence_weights::{
    CONTRASTIVE_ACTIVE_LANE_RHO_THRESHOLD, StemDivergenceProfile, compute_stem_divergence_profile,
};
use crate::error::TrainError;
use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossWeights};
use crate::solver::model::SonaModelF64;
use crate::solver::pass2_opt::theta::{ParamKind, TIER_QUADS, ThetaLayout};

use super::multistem_eval::{MultiStemAudioSlice, PerStemFilmState};

/// Minimum `FiLM` per-lane modulation infinity norm flagging a control-bearing `Arena 0` lane.
pub(crate) const ANCHOR_DELTA_PHI_INF_THRESHOLD: f64 = 1.0e-3;
/// Minimum carrier and readout squared norm required at anchor discovery (`0.25 * ANCHOR_FLOOR_MIN`),
/// ensuring discovered lanes never birth an anchor violated by `work_model` itself.
pub(crate) const ANCHOR_ACTIVE_ENERGY_EPS: f64 = ANCHOR_HARD_FLOOR_RATIO * ANCHOR_FLOOR_MIN;
/// Discovery fraction converting observed lane carrier/readout leverage into minimum floors.
pub(crate) const ANCHOR_DISCOVERY_FLOOR_FRACTION: f64 = 0.25;
/// Lower clamp on discovered per-lane carrier/readout leverage floor (`1e-4`).
pub(crate) const ANCHOR_FLOOR_MIN: f64 = 1.0e-4;
/// Upper clamp on discovered per-lane carrier/readout leverage floor (`0.25`).
pub(crate) const ANCHOR_FLOOR_MAX: f64 = 0.25;
/// Initial penalty scale assigned when active off-center divergence crosses threshold (`0.05`).
pub(crate) const ANCHOR_INIT_WEIGHT: f64 = 0.05;
/// Outer-block tapering factor applied once `StarCenter` UATT reaches `<= 0.0 dB` with healthy lanes.
pub(crate) const ANCHOR_TAPER_SCALE: f64 = 0.1;
/// Fraction of `lane_floor_*` required on every active lane before outer tapering engages (`0.5`).
pub(crate) const ANCHOR_TAPER_LANE_MIN_RATIO: f64 = 0.5;
/// Minimum non-collapse floor fraction enforced by [`preserves_control_leverage_floors`] (`0.25`).
pub(crate) const ANCHOR_HARD_FLOOR_RATIO: f64 = 0.25;

const _: () = assert!(ANCHOR_DELTA_PHI_INF_THRESHOLD > 0.0);
const _: () = assert!(
    ANCHOR_ACTIVE_ENERGY_EPS > 0.0
        && ANCHOR_ACTIVE_ENERGY_EPS >= ANCHOR_HARD_FLOOR_RATIO * ANCHOR_FLOOR_MIN
);
const _: () = assert!(ANCHOR_FLOOR_MIN > 0.0 && ANCHOR_FLOOR_MIN < ANCHOR_FLOOR_MAX);
const _: () =
    assert!(ANCHOR_INIT_WEIGHT > 0.0 && ANCHOR_TAPER_SCALE > 0.0 && ANCHOR_TAPER_SCALE < 1.0);
const _: () =
    assert!(ANCHOR_HARD_FLOOR_RATIO > 0.0 && ANCHOR_HARD_FLOOR_RATIO < ANCHOR_TAPER_LANE_MIN_RATIO);

/// Compact `Arena 0` control-lane leverage anchor discovered by `#7` Contrastive `FiLM`
/// when representative off-center stems diverge beyond $\max_d \rho_{s,d} > 2.0$.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ControlLeverageAnchor {
    /// Mask of active `Arena 0` lanes (`0..16`, `q * 4 + c`) carrying off-center `FiLM` leverage.
    pub active_lane_mask: [bool; 16],
    /// Minimum nonlinear carrier floor `adaa_drive^2 + out_gain^2` per active lane.
    pub lane_floor_carrier_sq: [f64; 16],
    /// Minimum readout leverage floor `sum_col w_ro[lane][0..12]^2` per active lane.
    pub lane_floor_readout_sq: [f64; 16],
    /// Taperable penalty scale (`0.0` when inactive or `max_rho <= 2.0`).
    pub anchor_weight: f64,
}

#[inline]
#[must_use]
fn lane_carrier_and_readout_sq(model: &SonaModelF64, lane: usize) -> (f64, f64) {
    let q = lane / 4;
    let c = lane % 4;
    let quad = &model.core_quads[q];
    let c_l = quad.adaa_drive[c] * quad.adaa_drive[c] + quad.out_gain[c] * quad.out_gain[c];
    let mut r_l = 0.0_f64;
    for col in 0..12 {
        let w = model.w_ro[lane][col];
        r_l += w * w;
    }
    (c_l, r_l)
}

#[inline]
#[must_use]
fn uatt_weights_l1_sum(w: &UattLossWeights) -> f64 {
    w.w_phase_lock
        + w.w_ltas_erb
        + w.w_harm_fine
        + w.w_skew_5view
        + w.w_dyn_env
        + w.w_mod_am
        + w.w_bispectrum
        + w.w_fm_spin
        + w.w_stereo
        + w.w_env_ot
        + w.w_oob
        + w.w_rba
}

#[inline]
#[must_use]
fn scale_uatt_weights(w: UattLossWeights, scale: f64) -> UattLossWeights {
    UattLossWeights {
        w_phase_lock: w.w_phase_lock * scale,
        w_ltas_erb: w.w_ltas_erb * scale,
        w_harm_fine: w.w_harm_fine * scale,
        w_skew_5view: w.w_skew_5view * scale,
        w_dyn_env: w.w_dyn_env * scale,
        w_mod_am: w.w_mod_am * scale,
        w_bispectrum: w.w_bispectrum * scale,
        w_fm_spin: w.w_fm_spin * scale,
        w_stereo: w.w_stereo * scale,
        w_env_ot: w.w_env_ot * scale,
        w_oob: w.w_oob * scale,
        w_rba: w.w_rba * scale,
        w_tf_sinkhorn: w.w_tf_sinkhorn * scale,
        w_mse: w.w_mse * scale,
    }
}

/// Computes audio-only per-stem divergence profiles `w_{s,d}^StageC` against `star_loss_eval`,
/// returning `(profiles, stem_weights)` indexed over `[StarCenter, rep_0, ..., rep_{K-1}]`.
/// Representative stem weights preserve the exact relative domain distribution of `prof.weights`
/// while normalizing total `L1` weight to match `star_weights` so `StarCenter` and `L_disent`
/// remain commensurately scaled against `rep_stems` in `Phase 2B`.
pub(crate) fn compute_contrastive_stem_profiles_and_weights(
    star_loss_eval: &SharedUattLossEvaluator,
    star_weights: UattLossWeights,
    rep_stems: &[MultiStemAudioSlice<'_>],
    is_stereo: bool,
) -> Result<(Vec<StemDivergenceProfile>, Vec<UattLossWeights>), TrainError> {
    let mut profiles = Vec::with_capacity(rep_stems.len());
    let mut stem_weights = Vec::with_capacity(1 + rep_stems.len());
    stem_weights.push(star_weights);
    let star_l1 = uatt_weights_l1_sum(&star_weights);
    for st in rep_stems {
        let prof = compute_stem_divergence_profile(star_loss_eval, st.tgt_l, st.tgt_r, is_stereo)?;
        let rep_l1 = uatt_weights_l1_sum(&prof.weights);
        let w_scaled = if star_l1 > 0.0 && rep_l1 > 0.0 && rep_l1.is_finite() {
            scale_uatt_weights(prof.weights, star_l1 / rep_l1)
        } else {
            prof.weights
        };
        stem_weights.push(w_scaled);
        profiles.push(prof);
    }
    Ok((profiles, stem_weights))
}

/// Discovers a [`ControlLeverageAnchor`] from Phase-2B divergence profiles, learned `FiLM`
/// modulation deltas, and post-FiLM `work_model` `Arena 0` parameters (`None` when
/// `max_rho <= 2.0`).
#[must_use]
pub(crate) fn discover_control_leverage_anchor(
    rep_div_profiles: &[StemDivergenceProfile],
    film: &PerStemFilmState,
    work_model: &SonaModelF64,
) -> Option<ControlLeverageAnchor> {
    let max_rho = rep_div_profiles
        .iter()
        .map(|p| p.max_rho)
        .fold(0.0_f64, f64::max);
    if !max_rho.is_finite()
        || max_rho <= CONTRASTIVE_ACTIVE_LANE_RHO_THRESHOLD
        || film.num_rep_stems == 0
    {
        return None;
    }

    let mut lane_max_delta = [0.0_f64; 16];
    let mut carrier_sq = [0.0_f64; 16];
    let mut readout_sq = [0.0_f64; 16];
    let check_lanes = film.num_lanes.min(16);

    for (lane, delta_slot) in lane_max_delta.iter_mut().enumerate().take(check_lanes) {
        let (c_l, r_l) = lane_carrier_and_readout_sq(work_model, lane);
        carrier_sq[lane] = c_l;
        readout_sq[lane] = r_l;
        let mut max_inf = 0.0_f64;
        for rep_idx in 0..film.num_rep_stems {
            for &dv in film.lane_slice(rep_idx, lane) {
                let a = dv.abs();
                if a.is_finite() && a > max_inf {
                    max_inf = a;
                }
            }
        }
        *delta_slot = max_inf;
    }

    let mut min_readout_sq = readout_sq;
    for (lane, slot) in min_readout_sq.iter_mut().enumerate().take(check_lanes) {
        for ti in 0..4 {
            if let Some(r_ov) = tier_override_lane_readout_sq(work_model, ti, lane) {
                *slot = (*slot).min(r_ov);
            }
        }
    }
    let lane_supports_floor = |lane: usize| -> bool {
        carrier_sq[lane] >= ANCHOR_ACTIVE_ENERGY_EPS
            && min_readout_sq[lane] >= ANCHOR_ACTIVE_ENERGY_EPS
    };

    let mut active_lane_mask = [false; 16];
    let mut any_active = false;
    for lane in 0..check_lanes {
        if lane_max_delta[lane] > ANCHOR_DELTA_PHI_INF_THRESHOLD && lane_supports_floor(lane) {
            active_lane_mask[lane] = true;
            any_active = true;
        }
    }

    if !any_active {
        let peak_delta = lane_max_delta[..check_lanes]
            .iter()
            .copied()
            .fold(0.0_f64, f64::max);
        if peak_delta > 0.0 {
            let cutoff = 0.5 * peak_delta;
            for lane in 0..check_lanes {
                if lane_max_delta[lane] >= cutoff
                    && lane_max_delta[lane] > 0.0
                    && lane_supports_floor(lane)
                {
                    active_lane_mask[lane] = true;
                    any_active = true;
                }
            }
        }
    }

    if !any_active {
        return None;
    }

    let mut lane_floor_carrier_sq = [0.0_f64; 16];
    let mut lane_floor_readout_sq = [0.0_f64; 16];
    for lane in 0..16 {
        if active_lane_mask[lane] {
            lane_floor_carrier_sq[lane] = (ANCHOR_DISCOVERY_FLOOR_FRACTION * carrier_sq[lane])
                .clamp(ANCHOR_FLOOR_MIN, ANCHOR_FLOOR_MAX);
            lane_floor_readout_sq[lane] = (ANCHOR_DISCOVERY_FLOOR_FRACTION * min_readout_sq[lane])
                .clamp(ANCHOR_FLOOR_MIN, ANCHOR_FLOOR_MAX);
        }
    }

    Some(ControlLeverageAnchor {
        active_lane_mask,
        lane_floor_carrier_sq,
        lane_floor_readout_sq,
        anchor_weight: ANCHOR_INIT_WEIGHT,
    })
}

/// Computes the frozen outer-block penalty scale `eff_w` from `anchor`, committed `model`, and
/// `star_uatt_score_db`. Never called dynamically on trial iterates inside inner line searches.
#[must_use]
pub(crate) fn compute_outer_anchor_eff_weight(
    anchor: &ControlLeverageAnchor,
    model: &SonaModelF64,
    star_uatt_score_db: f64,
) -> f64 {
    if !anchor.anchor_weight.is_finite()
        || anchor.anchor_weight <= 0.0
        || !anchor.active_lane_mask.iter().any(|&a| a)
    {
        return 0.0;
    }
    let all_healthy = anchor
        .active_lane_mask
        .iter()
        .enumerate()
        .filter(|(_, active)| **active)
        .all(|(lane, _)| {
            let (c_l, r_l) = lane_carrier_and_readout_sq(model, lane);
            c_l >= ANCHOR_TAPER_LANE_MIN_RATIO * anchor.lane_floor_carrier_sq[lane]
                && r_l >= ANCHOR_TAPER_LANE_MIN_RATIO * anchor.lane_floor_readout_sq[lane]
        });
    if star_uatt_score_db.is_finite() && star_uatt_score_db <= 0.0 && all_healthy {
        ANCHOR_TAPER_SCALE * anchor.anchor_weight
    } else {
        anchor.anchor_weight
    }
}

/// Evaluates the $C^1$-smooth squared-deficit control-lane leverage penalty
/// $L_{\text{ctrl-anchor}} = \text{eff\_w} \sum_l (\text{def}_{c,l}^2 + \text{def}_{r,l}^2)$
/// and writes exact physical $\theta$-space partial derivatives into `grad_theta_out`.
pub(crate) fn eval_control_leverage_anchor_and_grad(
    anchor: &ControlLeverageAnchor,
    model: &SonaModelF64,
    eff_w: f64,
    layout: Option<&ThetaLayout>,
    mut grad_theta_out: Option<&mut [f64]>,
) -> f64 {
    if let Some(ref mut g) = grad_theta_out {
        g.fill(0.0);
    }
    if !eff_w.is_finite() || eff_w <= 0.0 {
        return 0.0;
    }

    let mut loss = 0.0_f64;
    let mut dc_scale = [0.0_f64; 16];
    let mut dr_scale = [0.0_f64; 16];
    let mut any_nonzero_grad = false;

    for lane in 0..16 {
        if !anchor.active_lane_mask[lane] {
            continue;
        }
        let (c_l, r_l) = lane_carrier_and_readout_sq(model, lane);
        let def_c = (anchor.lane_floor_carrier_sq[lane] - c_l).max(0.0);
        let def_r = (anchor.lane_floor_readout_sq[lane] - r_l).max(0.0);
        loss += eff_w * (def_c * def_c + def_r * def_r);
        if def_c > 0.0 {
            dc_scale[lane] = -4.0 * eff_w * def_c;
            any_nonzero_grad = true;
        }
        if def_r > 0.0 {
            dr_scale[lane] = -4.0 * eff_w * def_r;
            any_nonzero_grad = true;
        }
    }

    if any_nonzero_grad && let (Some(l_ref), Some(g_out)) = (layout, grad_theta_out) {
        for (idx, kind) in l_ref.entries_kinds().into_iter().enumerate() {
            if idx >= g_out.len() {
                break;
            }
            match kind {
                ParamKind::CoreAdaaDrive(q, c) if q < 4 && c < 4 => {
                    let lane = q * 4 + c;
                    g_out[idx] = dc_scale[lane] * model.core_quads[q].adaa_drive[c];
                }
                ParamKind::CoreOutGain(q, c) if q < 4 && c < 4 => {
                    let lane = q * 4 + c;
                    g_out[idx] = dc_scale[lane] * model.core_quads[q].out_gain[c];
                }
                ParamKind::WReadout(row, col) if row < 16 && col < 12 => {
                    g_out[idx] = dr_scale[row] * model.w_ro[row][col];
                }
                _ => {}
            }
        }
    }

    loss
}

#[inline]
#[must_use]
fn tier_override_lane_readout_sq(model: &SonaModelF64, ti: usize, lane: usize) -> Option<f64> {
    let t = ti.min(3);
    if lane >= TIER_QUADS[t] * 4 {
        return None;
    }
    let ov = model.tier_overrides[t].as_deref()?;
    let mut r_sq = 0.0_f64;
    for col in 0..6 {
        let w = model.w_ro[lane][col];
        r_sq += w * w;
    }
    for col in 6..12 {
        let w = ov.w_ro[lane][col];
        r_sq += w * w;
    }
    Some(r_sq)
}

/// Reconciles active anchored `Arena 0` lanes between top-level `model.w_ro` and populated
/// `model.tier_overrides[..=max_tier]` so a stale or collapsed override from `Pass 3` cannot
/// overwrite a healthy top-level lane (or vice versa) during `Pass 2D` synchronization.
pub(crate) fn reconcile_anchored_tier_overrides(
    anchor_opt: Option<&ControlLeverageAnchor>,
    model: &mut SonaModelF64,
    max_tier: usize,
) {
    let Some(anchor) = anchor_opt else {
        return;
    };
    let mt = max_tier.min(3);
    for lane in 0..16 {
        if !anchor.active_lane_mask[lane] {
            continue;
        }
        let min_r = ANCHOR_HARD_FLOOR_RATIO * anchor.lane_floor_readout_sq[lane];
        let (_, top_r) = lane_carrier_and_readout_sq(model, lane);
        if top_r < min_r
            && let Some(r_ov) = tier_override_lane_readout_sq(model, mt, lane)
            && r_ov >= min_r
            && let Some(ov) = model.tier_overrides[mt].as_deref()
        {
            model.w_ro[lane][6..12].copy_from_slice(&ov.w_ro[lane][6..12]);
        }
        let (_, healed_top_r) = lane_carrier_and_readout_sq(model, lane);
        if healed_top_r >= min_r {
            for ti in 0..=mt {
                if let Some(r_ov) = tier_override_lane_readout_sq(model, ti, lane)
                    && r_ov < min_r
                    && let Some(ov) = model.tier_overrides[ti].as_deref_mut()
                {
                    ov.w_ro[lane][6..12].copy_from_slice(&model.w_ro[lane][6..12]);
                }
            }
        }
    }
}

/// Returns `true` iff `anchor_opt` is `None` or every active `Arena 0` lane maintains at least
/// `0.25 * floor_c[l]` carrier energy and `0.25 * floor_r[l]` readout energy across both top-level
/// readouts and populated `tier_overrides`.
#[must_use]
pub(crate) fn preserves_control_leverage_floors(
    anchor_opt: Option<&ControlLeverageAnchor>,
    model: &SonaModelF64,
) -> bool {
    let Some(anchor) = anchor_opt else {
        return true;
    };
    for lane in 0..16 {
        if !anchor.active_lane_mask[lane] {
            continue;
        }
        let min_c = ANCHOR_HARD_FLOOR_RATIO * anchor.lane_floor_carrier_sq[lane];
        let min_r = ANCHOR_HARD_FLOOR_RATIO * anchor.lane_floor_readout_sq[lane];
        let (c_l, r_l) = lane_carrier_and_readout_sq(model, lane);
        if c_l < min_c || r_l < min_r {
            return false;
        }
        for ti in 0..4 {
            if let Some(r_ov) = tier_override_lane_readout_sq(model, ti, lane)
                && r_ov < min_r
            {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_anchor_and_model() -> (ControlLeverageAnchor, SonaModelF64) {
        let mut model = SonaModelF64::new(48_000.0);
        model.core_quads[0].adaa_drive[1] = 0.14;
        model.core_quads[0].out_gain[1] = 0.09;
        model.w_ro[1][6] = 0.08;
        model.w_ro[1][7] = -0.06;

        model.core_quads[2].adaa_drive[0] = 0.35;
        model.core_quads[2].out_gain[0] = 0.25;
        model.w_ro[8][6] = 0.22;

        let mut active_lane_mask = [false; 16];
        active_lane_mask[1] = true;
        active_lane_mask[8] = true;
        let mut lane_floor_carrier_sq = [0.0_f64; 16];
        lane_floor_carrier_sq[1] = 0.08;
        lane_floor_carrier_sq[8] = 0.05;
        let mut lane_floor_readout_sq = [0.0_f64; 16];
        lane_floor_readout_sq[1] = 0.05;
        lane_floor_readout_sq[8] = 0.04;

        let anchor = ControlLeverageAnchor {
            active_lane_mask,
            lane_floor_carrier_sq,
            lane_floor_readout_sq,
            anchor_weight: 0.05,
        };
        (anchor, model)
    }

    #[test]
    fn test_eval_control_leverage_anchor_central_fd_and_tapering() {
        let (anchor, mut model) = sample_anchor_and_model();
        let layout = ThetaLayout::for_tier_from_model_qat(&model, 0, false, 128.0, 0.999);
        let (theta, _) = layout.pack(&model);
        let mut gx = vec![0.0_f64; layout.dim()];
        let eff_w = compute_outer_anchor_eff_weight(&anchor, &model, 1.5);
        assert_eq!(eff_w, anchor.anchor_weight);

        let l0 = eval_control_leverage_anchor_and_grad(
            &anchor,
            &model,
            eff_w,
            Some(&layout),
            Some(&mut gx),
        );
        assert!(l0 > 0.0);

        let eps = 1.0e-6_f64;
        let kinds = layout.entries_kinds();
        let mut checked = 0_usize;
        for (idx, kind) in kinds.iter().enumerate() {
            if !matches!(
                kind,
                ParamKind::CoreAdaaDrive(0, 1)
                    | ParamKind::CoreOutGain(0, 1)
                    | ParamKind::WReadout(1, 6)
                    | ParamKind::WReadout(1, 7)
                    | ParamKind::CoreAdaaDrive(2, 0)
            ) {
                continue;
            }
            let mut tp = theta.clone();
            let mut tm = theta.clone();
            tp[idx] += eps;
            tm[idx] -= eps;
            let (mut mp, mut mm) = (model.clone(), model.clone());
            layout.unpack(&tp, &mut mp);
            layout.unpack(&tm, &mut mm);
            let lp = eval_control_leverage_anchor_and_grad(&anchor, &mp, eff_w, None, None);
            let lm = eval_control_leverage_anchor_and_grad(&anchor, &mm, eff_w, None, None);
            let fd = (lp - lm) / (2.0 * eps);
            let ana = gx[idx];
            let scale = ana.abs().max(fd.abs()).max(1.0e-8);
            assert!(
                (ana - fd).abs() < 1.0e-6 * scale,
                "anchor FD {kind:?}: ana={ana} fd={fd}"
            );
            checked += 1;
        }
        assert!(checked >= 4);

        // Strengthen lane 1 above floors, preserve lane 8, and verify outer-block tapering + floors.
        model.core_quads[0].adaa_drive[1] = 0.40;
        model.w_ro[1][6] = 0.30;
        assert!(preserves_control_leverage_floors(Some(&anchor), &model));
        let tapered_w = compute_outer_anchor_eff_weight(&anchor, &model, -0.5);
        assert!((tapered_w - 0.1 * anchor.anchor_weight).abs() < 1.0e-15);

        model.w_ro[1] = [0.0; 12];
        assert!(!preserves_control_leverage_floors(Some(&anchor), &model));
    }

    #[test]
    fn test_discover_control_leverage_anchor_respects_rho_threshold() {
        let mut model = SonaModelF64::new(48_000.0);
        model.core_quads[0].adaa_drive[2] = 0.8;
        model.w_ro[2][6] = 0.5;
        let mut film = PerStemFilmState::zeros(1, 4);
        film.delta_phi[2 * 5 + 2] = 0.05;

        let low_prof = StemDivergenceProfile {
            rho: [1.5; 12],
            active: [true; 12],
            max_rho: 1.5,
            weights: UattLossWeights::default(),
        };
        assert!(discover_control_leverage_anchor(&[low_prof], &film, &model).is_none());

        let high_prof = StemDivergenceProfile {
            rho: [3.2; 12],
            active: [true; 12],
            max_rho: 3.2,
            weights: UattLossWeights::default(),
        };
        let anchor = discover_control_leverage_anchor(&[high_prof], &film, &model)
            .expect("rho > 2.0 must discover anchor");
        assert!(anchor.active_lane_mask[2]);
        assert!(!anchor.active_lane_mask[0]);
        assert!(anchor.lane_floor_carrier_sq[2] >= ANCHOR_FLOOR_MIN);
        assert!(anchor.lane_floor_readout_sq[2] >= ANCHOR_FLOOR_MIN);
        assert_eq!(anchor.anchor_weight, ANCHOR_INIT_WEIGHT);
    }

    #[test]
    fn test_discover_control_leverage_anchor_skips_dead_readout_lanes_for_birth_feasibility() {
        let mut model = SonaModelF64::new(48_000.0);
        model.core_quads[3].adaa_drive[3] = 0.50;
        model.w_ro[15][6] = 9.0e-4; // readout_sq = 8.1e-7 < 2.5e-5 min floor
        let mut film = PerStemFilmState::zeros(1, 16);
        film.delta_phi[15 * 5 + 2] = 0.08;

        let high_prof = StemDivergenceProfile {
            rho: [3.5; 12],
            active: [true; 12],
            max_rho: 3.5,
            weights: UattLossWeights::default(),
        };
        assert!(
            discover_control_leverage_anchor(&[high_prof], &film, &model).is_none(),
            "carrier-only lane with sub-floor readout must not produce infeasible anchor"
        );

        // Add one genuinely active lane while keeping lane 15 dead-readout: only live lane anchors.
        model.core_quads[0].adaa_drive[1] = 0.40;
        model.w_ro[1][6] = 0.25;
        film.delta_phi[5 + 2] = 0.04;
        let anchor = discover_control_leverage_anchor(&[high_prof], &film, &model)
            .expect("live carrier + readout lane must discover feasible anchor");
        assert!(anchor.active_lane_mask[1]);
        assert!(!anchor.active_lane_mask[15]);
        assert!(preserves_control_leverage_floors(Some(&anchor), &model));
    }

    #[test]
    fn test_compute_contrastive_stem_profiles_and_weights_preserves_star_l1_scale() {
        use core::f64::consts::TAU;

        use crate::perceptual::loss::UattLossConfig;

        let sr = 48_000.0_f64;
        let n = 512_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|t| 0.35 * (TAU * 220.0 * (t as f64) / sr).sin())
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|t| 0.30 * (TAU * 220.0 * (t as f64) / sr + 0.2).sin())
            .collect();
        let star_l: Vec<f64> = in_l.iter().map(|&x| 0.55 * x).collect();
        let star_r: Vec<f64> = in_r.iter().map(|&x| 0.50 * x).collect();
        let drv_l: Vec<f64> = in_l.iter().map(|&x| 0.70 * (3.2 * x).tanh()).collect();
        let drv_r: Vec<f64> = in_r.iter().map(|&x| 0.65 * (3.2 * x).tanh()).collect();

        let star_eval = SharedUattLossEvaluator::new(
            &in_l,
            &star_l,
            &star_r,
            UattLossConfig {
                sample_rate_hz: sr,
                warmup: 32,
                is_stereo: true,
                ..UattLossConfig::default()
            },
        )
        .expect("star eval");
        let star_w = UattLossWeights::default();
        let rep = [MultiStemAudioSlice {
            in_l: &in_l,
            in_r: &in_r,
            tgt_l: &drv_l,
            tgt_r: &drv_r,
        }];
        let (profs, stem_w) =
            compute_contrastive_stem_profiles_and_weights(&star_eval, star_w, &rep, true)
                .expect("profiles and weights");
        assert_eq!(profs.len(), 1);
        assert_eq!(stem_w.len(), 2);
        let star_l1 = uatt_weights_l1_sum(&stem_w[0]);
        let rep_l1 = uatt_weights_l1_sum(&stem_w[1]);
        assert!(
            (rep_l1 - star_l1).abs() < 1.0e-11,
            "rep L1 weight ({rep_l1}) must match star L1 weight ({star_l1})"
        );
        let raw_ratio = profs[0].weights.w_phase_lock / profs[0].weights.w_ltas_erb;
        let scaled_ratio = stem_w[1].w_phase_lock / stem_w[1].w_ltas_erb;
        assert!((raw_ratio - scaled_ratio).abs() < 1.0e-10 * raw_ratio);
    }
}
