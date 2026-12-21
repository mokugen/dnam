#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! Merged `ReferencePivot` `ExtractedPhysics` + comb/echo/Schoukens–Pintelon physics extraction
//! (`stimulus::pipeline::fullband::star_physics`).

use std::collections::BTreeMap;

use crate::proj::schema::ExtractedPhysics;
use crate::stimulus::physics_probe;
use crate::stimulus::pipeline::schoukens::{
    OddRandomMultisinePlan, Regime2DecayInput, SchoukensAnalysisConfig,
    analyze_schoukens_pintelon_physics,
};

/// Input slices for [`compute_star_schoukens_physics`].
#[derive(Debug)]
pub(super) struct StarPhysicsInputs<'a> {
    pub plan: &'a OddRandomMultisinePlan,
    pub r1_dry_period_l: &'a [f32],
    pub r1_settled_periods_l: &'a [&'a [f32]],
    pub r1_settled_periods_r: Option<&'a [&'a [f32]]>,
    pub aligned_wet_r2_l: &'a [f32],
    pub aligned_wet_r2_r: Option<&'a [f32]>,
    pub r2_gap_ranges: &'a [(usize, usize)],
    pub coreset_dry_l: &'a [f32],
    pub coreset_dry_r: Option<&'a [f32]>,
    pub coreset_wet_l: &'a [f32],
    pub coreset_wet_r: Option<&'a [f32]>,
    pub probe_comb_dry_l: &'a [f32],
    pub probe_comb_wet_l: &'a [f32],
    pub probe_comb_wet_r: Option<&'a [f32]>,
    pub probe_carrier_bins: &'a [usize],
    pub coreset_regime_offsets: [u32; 5],
    pub calb_noise_floor_dbfs: f32,
}

/// Computes merged `ExtractedPhysics` + `user_metadata` combining comb/echo probe telemetry and
/// `Schoukens–Pintelon` (`BLA`, even/odd distortion, `Law 0.A` variance, `EDC` $T_{60}$, offsets).
pub(super) fn compute_star_schoukens_physics(
    inputs: StarPhysicsInputs<'_>,
) -> (ExtractedPhysics, BTreeMap<String, serde_json::Value>) {
    let coreset_probe_len = 13_824
        .min(inputs.coreset_dry_l.len())
        .min(inputs.coreset_wet_l.len());
    let comb_len = 4_608
        .min(inputs.probe_comb_dry_l.len())
        .min(inputs.probe_comb_wet_l.len());
    let tail_start = inputs.r2_gap_ranges.last().map_or(
        inputs.probe_comb_wet_l.len().saturating_sub(4_608),
        |&(gs, ge)| {
            if ge.saturating_sub(gs) >= 4_608 && ge <= inputs.aligned_wet_r2_l.len() {
                gs
            } else {
                inputs.probe_comb_wet_l.len().saturating_sub(4_608)
            }
        },
    );
    let (tail_l, tail_r) = if let Some(&(gs, ge)) = inputs.r2_gap_ranges.last()
        && ge.saturating_sub(gs) >= 4_608
        && ge <= inputs.aligned_wet_r2_l.len()
    {
        (
            &inputs.aligned_wet_r2_l[tail_start..tail_start + 4_608],
            inputs
                .aligned_wet_r2_r
                .filter(|r| tail_start + 4_608 <= r.len())
                .map(|r| &r[tail_start..tail_start + 4_608])
                .or_else(|| {
                    inputs
                        .probe_comb_wet_r
                        .map(|r| &r[r.len().saturating_sub(4_608)..])
                }),
        )
    } else {
        (
            &inputs.probe_comb_wet_l[inputs.probe_comb_wet_l.len().saturating_sub(4_608)..],
            inputs
                .probe_comb_wet_r
                .map(|r| &r[r.len().saturating_sub(4_608)..]),
        )
    };

    let full_core_len = inputs.coreset_dry_l.len().min(inputs.coreset_wet_l.len());
    let mut r1_cat_dry = Vec::new();
    let mut r1_cat_wet_l = Vec::new();
    let mut r1_cat_wet_r = Vec::new();
    let (lfo_probe_dry_l, lfo_probe_wet_l, lfo_probe_wet_r) = if full_core_len >= 4 * 48_000 {
        (
            Some(&inputs.coreset_dry_l[..full_core_len]),
            Some(&inputs.coreset_wet_l[..full_core_len]),
            inputs
                .coreset_wet_r
                .filter(|r| r.len() >= full_core_len)
                .map(|r| &r[..full_core_len]),
        )
    } else if !inputs.r1_dry_period_l.is_empty() && !inputs.r1_settled_periods_l.is_empty() {
        let p_len = inputs.r1_dry_period_l.len();
        let total_r1: usize = inputs
            .r1_settled_periods_l
            .iter()
            .map(|p| p.len().min(p_len))
            .sum();
        if total_r1 >= 48_000.max(full_core_len) {
            r1_cat_dry.reserve(total_r1);
            r1_cat_wet_l.reserve(total_r1);
            let has_r = inputs
                .r1_settled_periods_r
                .is_some_and(|rs| rs.len() == inputs.r1_settled_periods_l.len());
            if has_r {
                r1_cat_wet_r.reserve(total_r1);
            }
            for (idx, wl_p) in inputs.r1_settled_periods_l.iter().enumerate() {
                let n_p = wl_p.len().min(p_len);
                r1_cat_dry.extend_from_slice(&inputs.r1_dry_period_l[..n_p]);
                r1_cat_wet_l.extend_from_slice(&wl_p[..n_p]);
                if let Some(wr_ps) = inputs.r1_settled_periods_r
                    && has_r
                    && wr_ps[idx].len() >= n_p
                {
                    r1_cat_wet_r.extend_from_slice(&wr_ps[idx][..n_p]);
                }
            }
            (
                Some(r1_cat_dry.as_slice()),
                Some(r1_cat_wet_l.as_slice()),
                (has_r && r1_cat_wet_r.len() == r1_cat_wet_l.len())
                    .then_some(r1_cat_wet_r.as_slice()),
            )
        } else if full_core_len > coreset_probe_len {
            (
                Some(&inputs.coreset_dry_l[..full_core_len]),
                Some(&inputs.coreset_wet_l[..full_core_len]),
                inputs
                    .coreset_wet_r
                    .filter(|r| r.len() >= full_core_len)
                    .map(|r| &r[..full_core_len]),
            )
        } else {
            (None, None, None)
        }
    } else if full_core_len > coreset_probe_len {
        (
            Some(&inputs.coreset_dry_l[..full_core_len]),
            Some(&inputs.coreset_wet_l[..full_core_len]),
            inputs
                .coreset_wet_r
                .filter(|r| r.len() >= full_core_len)
                .map(|r| &r[..full_core_len]),
        )
    } else {
        (None, None, None)
    };

    let mut base =
        physics_probe::extract_star_physics_from_input(&physics_probe::StarAudioProbeInput {
            coreset_dry_l: &inputs.coreset_dry_l[..coreset_probe_len],
            coreset_dry_r: inputs
                .coreset_dry_r
                .map(|r| &r[..coreset_probe_len.min(r.len())]),
            coreset_wet_l: &inputs.coreset_wet_l[..coreset_probe_len],
            coreset_wet_r: inputs
                .coreset_wet_r
                .map(|r| &r[..coreset_probe_len.min(r.len())]),
            comb_dry_l: &inputs.probe_comb_dry_l[..comb_len],
            comb_wet_l: &inputs.probe_comb_wet_l[..comb_len],
            comb_wet_r: inputs.probe_comb_wet_r.map(|r| &r[..comb_len.min(r.len())]),
            tail_wet_l: tail_l,
            tail_wet_r: tail_r,
            lfo_probe_dry_l,
            lfo_probe_wet_l,
            lfo_probe_wet_r,
            carrier_bins: inputs.probe_carrier_bins,
        });

    let sp = analyze_schoukens_pintelon_physics(
        inputs.plan,
        inputs.r1_dry_period_l,
        inputs.r1_settled_periods_l,
        inputs.r1_settled_periods_r,
        Regime2DecayInput {
            wet_l: inputs.aligned_wet_r2_l,
            wet_r: inputs.aligned_wet_r2_r,
            gap_ranges: inputs.r2_gap_ranges,
        },
        SchoukensAnalysisConfig {
            calb_noise_floor_dbfs: inputs.calb_noise_floor_dbfs,
            coreset_regime_offsets: inputs.coreset_regime_offsets,
        },
    );
    sp.apply_to_extracted_physics(&mut base.extracted);
    if inputs.r1_settled_periods_l.len() >= 2 && !sp.law0a_ltv_flag {
        base.extracted.lfo_freqs_hz.clear();
        base.metadata
            .insert("phys_lfo_hz".to_string(), serde_json::json!(0.0));
        base.metadata
            .insert("phys_lfo_depth".to_string(), serde_json::json!(0.0));
    }
    if !sp.edc_t60_s.is_finite() || sp.edc_t60_s == 0.0 {
        base.extracted.edc_t60_s = 0.0;
    } else {
        base.metadata.insert(
            "phys_rt60_s".to_string(),
            serde_json::json!(f64::from(sp.edc_t60_s)),
        );
    }
    (base.extracted, base.metadata)
}
