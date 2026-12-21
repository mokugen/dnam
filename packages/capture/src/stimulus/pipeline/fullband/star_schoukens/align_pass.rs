#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! Two-pass `Law 0.A`/`PPM` fullband alignment, loopback deconvolution, and physics extraction
//! pass for `ReferencePivot` `Schoukens–Pintelon` captures.

use std::collections::BTreeMap;

use dnam_engine::schema::DnamError;

use crate::CANONICAL_TRAINER_SAMPLE_RATE_HZ;
use crate::align::{estimate_hybrid_multiregime_alignment, realign_fractional_kaiser64};
use crate::proj::schema::{ExtractedPhysics, LoopbackInverseFilter};
use crate::stimulus::pipeline::schoukens::{OddRandomMultisinePlan, SCHOUKENS_R1_PERIOD_SAMPLES};
use crate::stimulus::sealing::{SharedStemAlignment, clamp_lag_to_coherent_hf_wavefront};

use super::super::{StarPhysicsInputs, compute_star_schoukens_physics};

pub(super) type CoresetExtractor<'a> =
    &'a dyn Fn(&[f32], Option<&[f32]>) -> Result<(Vec<f32>, Option<Vec<f32>>), DnamError>;

pub(super) struct FullbandAlignContext<'a> {
    pub(super) dry_full_l: &'a [f32],
    pub(super) dry_full_r: Option<&'a [f32]>,
    pub(super) wet_full_l_raw: &'a [f32],
    pub(super) wet_full_r_raw: Option<&'a [f32]>,
    pub(super) plan: &'a OddRandomMultisinePlan,
    pub(super) r1_period_l: &'a [f32],
    pub(super) total_r1_periods: usize,
    pub(super) r2_gap_ranges_full: &'a [(usize, usize)],
    pub(super) tau_coarse: f64,
    pub(super) inv_r_probe: bool,
    pub(super) max_lag: usize,
    pub(super) calb_noise_floor_dbfs: f32,
    pub(super) coreset_offsets: [u32; 5],
    pub(super) core_dry_l: &'a [f32],
    pub(super) core_dry_r: Option<&'a [f32]>,
    pub(super) probe_comb_dry_l: &'a [f32],
    pub(super) probe_comb_wet_l: &'a [f32],
    pub(super) probe_comb_wet_r: Option<&'a [f32]>,
    pub(super) probe_carrier_bins: &'a [usize],
    pub(super) extract_coreset: CoresetExtractor<'a>,
    pub(super) loopback_inverse: Option<&'a LoopbackInverseFilter>,
}

pub(super) struct FullbandAlignOutput {
    pub(super) aligned_full_l: Vec<f32>,
    pub(super) aligned_full_r: Option<Vec<f32>>,
    pub(super) core_wet_l: Vec<f32>,
    pub(super) core_wet_r: Option<Vec<f32>>,
    pub(super) shared_align: SharedStemAlignment,
    pub(super) extracted_phys: ExtractedPhysics,
    pub(super) phys_meta: BTreeMap<String, serde_json::Value>,
}

struct PassAlignResult {
    wl_al: Vec<f32>,
    wr_al: Option<Vec<f32>>,
    core_wet_l: Vec<f32>,
    core_wet_r: Option<Vec<f32>>,
    ep: ExtractedPhysics,
    meta: BTreeMap<String, serde_json::Value>,
}

fn estimate_right_channel_polarity(
    ctx: &FullbandAlignContext<'_>,
    law0a_ltv_flag: bool,
    inv_l_fallback: bool,
) -> bool {
    match ctx.wet_full_r_raw {
        Some(wr) => {
            let ref_r = ctx.dry_full_r.unwrap_or(ctx.dry_full_l);
            let n_r = ref_r
                .len()
                .min(wr.len())
                .min(CANONICAL_TRAINER_SAMPLE_RATE_HZ as usize);
            if n_r >= 256 {
                match estimate_hybrid_multiregime_alignment(
                    &ref_r[..n_r],
                    &wr[..n_r],
                    CANONICAL_TRAINER_SAMPLE_RATE_HZ,
                    ctx.max_lag,
                    Some(ctx.tau_coarse),
                    law0a_ltv_flag,
                ) {
                    Ok(ar) if ar.linear_coherence >= 0.12 => ar.polarity_inverted,
                    _ => ctx.inv_r_probe,
                }
            } else {
                ctx.inv_r_probe
            }
        }
        None => inv_l_fallback,
    }
}

fn settled_r1_period_slices(buf: &[f32], total_r1_periods: usize) -> Vec<&[f32]> {
    (1..total_r1_periods)
        .filter_map(|p| {
            let s = p * SCHOUKENS_R1_PERIOD_SAMPLES;
            let e = s + SCHOUKENS_R1_PERIOD_SAMPLES;
            (e <= buf.len()).then(|| &buf[s..e])
        })
        .collect()
}

fn r1_settled_period_coherence(wl: &[f32], total_r1_periods: usize) -> Option<f64> {
    if total_r1_periods < 3 {
        return None;
    }
    let periods = settled_r1_period_slices(wl, total_r1_periods);
    if periods.len() < 2 {
        return None;
    }
    let p0 = periods[0];
    let e0: f64 = p0.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    if e0 <= 1.0e-18 {
        return None;
    }
    let mut min_coh = 1.0_f64;
    for pk in &periods[1..] {
        let (dot, ek) = p0
            .iter()
            .zip(*pk)
            .fold((0.0_f64, 0.0_f64), |(d, e), (&a, &b)| {
                let fa = f64::from(a);
                let fb = f64::from(b);
                (d + fa * fb, e + fb * fb)
            });
        let denom = (e0 * ek).sqrt();
        if denom <= 1.0e-18 {
            return None;
        }
        min_coh = min_coh.min((dot / denom).clamp(-1.0, 1.0));
    }
    Some(min_coh)
}

pub(super) fn extract_coreset_window(buf: &[f32], start: usize, len: usize) -> Vec<f32> {
    let end = (start + len).min(buf.len());
    if end > start {
        buf[start..end].to_vec()
    } else {
        vec![0.0_f32; len]
    }
}

pub(super) fn align_and_analyze_fullband_render(
    ctx: FullbandAlignContext<'_>,
) -> Result<FullbandAlignOutput, DnamError> {
    let n_l = ctx.dry_full_l.len().min(ctx.wet_full_l_raw.len());
    let mut align_l = estimate_hybrid_multiregime_alignment(
        &ctx.dry_full_l[..n_l],
        &ctx.wet_full_l_raw[..n_l],
        CANONICAL_TRAINER_SAMPLE_RATE_HZ,
        ctx.max_lag,
        Some(ctx.tau_coarse),
        false,
    )
    .map_err(|e| DnamError::SchemaValidationError(format!("hybrid alignment failed: {e}")))?;
    align_l.total_lag_samples = clamp_lag_to_coherent_hf_wavefront(
        &ctx.dry_full_l[..n_l],
        &ctx.wet_full_l_raw[..n_l],
        align_l.total_lag_samples,
        align_l.polarity_inverted,
        align_l.linear_coherence,
        align_l.clock_drift_ppm,
    );

    let mut invert_r = estimate_right_channel_polarity(&ctx, false, align_l.polarity_inverted);

    let run_pass =
        |lag: f64, ppm: f64, inv_l: bool, inv_r: bool| -> Result<PassAlignResult, DnamError> {
            let mut wl_al = realign_fractional_kaiser64(ctx.wet_full_l_raw, lag, ppm, inv_l);
            wl_al.truncate(n_l);
            let mut wr_al = ctx.wet_full_r_raw.map(|wr| {
                let n_r = wr
                    .len()
                    .min(ctx.dry_full_r.map_or(ctx.dry_full_l.len(), |r| r.len()));
                let mut al = realign_fractional_kaiser64(wr, lag, ppm, inv_r);
                al.truncate(n_r);
                al
            });
            if let Some(inv) = ctx.loopback_inverse
                && !inv.is_identity()
            {
                wl_al = inv.deconvolve_aligned_at_rate(&wl_al, CANONICAL_TRAINER_SAMPLE_RATE_HZ);
                wr_al = wr_al
                    .map(|r| inv.deconvolve_aligned_at_rate(&r, CANONICAL_TRAINER_SAMPLE_RATE_HZ));
            }
            let r1_l_refs = settled_r1_period_slices(&wl_al, ctx.total_r1_periods);
            let r1_r_vec = wr_al
                .as_deref()
                .map(|wr| settled_r1_period_slices(wr, ctx.total_r1_periods));
            let r1_r_refs = r1_r_vec.as_deref().filter(|v| !v.is_empty());
            let (core_wet_l, core_wet_r) = (ctx.extract_coreset)(&wl_al, wr_al.as_deref())?;
            let (ep, meta) = compute_star_schoukens_physics(StarPhysicsInputs {
                plan: ctx.plan,
                r1_dry_period_l: ctx.r1_period_l,
                r1_settled_periods_l: &r1_l_refs,
                r1_settled_periods_r: r1_r_refs,
                aligned_wet_r2_l: &wl_al,
                aligned_wet_r2_r: wr_al.as_deref(),
                r2_gap_ranges: ctx.r2_gap_ranges_full,
                coreset_dry_l: ctx.core_dry_l,
                coreset_dry_r: ctx.core_dry_r,
                coreset_wet_l: &core_wet_l,
                coreset_wet_r: core_wet_r.as_deref(),
                probe_comb_dry_l: ctx.probe_comb_dry_l,
                probe_comb_wet_l: ctx.probe_comb_wet_l,
                probe_comb_wet_r: ctx.probe_comb_wet_r,
                probe_carrier_bins: ctx.probe_carrier_bins,
                coreset_regime_offsets: ctx.coreset_offsets,
                calb_noise_floor_dbfs: ctx.calb_noise_floor_dbfs,
            });
            Ok(PassAlignResult {
                wl_al,
                wr_al,
                core_wet_l,
                core_wet_r,
                ep,
                meta,
            })
        };

    let mut pass = run_pass(
        align_l.total_lag_samples,
        align_l.clock_drift_ppm,
        align_l.polarity_inverted,
        invert_r,
    )?;

    let r1_degraded = if align_l.clock_drift_ppm.abs() > 0.0 && ctx.total_r1_periods >= 2 {
        let r1_end =
            (ctx.total_r1_periods * SCHOUKENS_R1_PERIOD_SAMPLES + ctx.max_lag + 64).min(n_l);
        let wl_zero_r1 = realign_fractional_kaiser64(
            &ctx.wet_full_l_raw[..r1_end],
            align_l.total_lag_samples,
            0.0,
            align_l.polarity_inverted,
        );
        match (
            r1_settled_period_coherence(&pass.wl_al, ctx.total_r1_periods),
            r1_settled_period_coherence(&wl_zero_r1, ctx.total_r1_periods),
        ) {
            (Some(coh_unskew), Some(coh_zero)) => coh_zero > coh_unskew + 1.0e-7,
            _ => false,
        }
    } else {
        false
    };

    if (pass.ep.law0a_ltv_flag || r1_degraded) && align_l.clock_drift_ppm.abs() > 0.0 {
        align_l = estimate_hybrid_multiregime_alignment(
            &ctx.dry_full_l[..n_l],
            &ctx.wet_full_l_raw[..n_l],
            CANONICAL_TRAINER_SAMPLE_RATE_HZ,
            ctx.max_lag,
            Some(ctx.tau_coarse),
            true,
        )
        .map_err(|e| DnamError::SchemaValidationError(format!("hybrid alignment failed: {e}")))?;
        align_l.total_lag_samples = clamp_lag_to_coherent_hf_wavefront(
            &ctx.dry_full_l[..n_l],
            &ctx.wet_full_l_raw[..n_l],
            align_l.total_lag_samples,
            align_l.polarity_inverted,
            align_l.linear_coherence,
            align_l.clock_drift_ppm,
        );
        invert_r = estimate_right_channel_polarity(&ctx, true, align_l.polarity_inverted);
        pass = run_pass(
            align_l.total_lag_samples,
            align_l.clock_drift_ppm,
            align_l.polarity_inverted,
            invert_r,
        )?;
    }

    let shared_align = SharedStemAlignment {
        lag_samples: align_l.total_lag_samples,
        clock_drift_ppm: align_l.clock_drift_ppm,
        invert_l: align_l.polarity_inverted,
        invert_r,
    };
    Ok(FullbandAlignOutput {
        aligned_full_l: pass.wl_al,
        aligned_full_r: pass.wr_al,
        core_wet_l: pass.core_wet_l,
        core_wet_r: pass.core_wet_r,
        shared_align,
        extracted_phys: pass.ep,
        phys_meta: pass.meta,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_r1_settled_period_coherence_detects_spurious_ppm_degradation() {
        let p_len = SCHOUKENS_R1_PERIOD_SAMPLES;
        let total_periods = 3_usize;
        let mut periodic = Vec::with_capacity(total_periods * p_len);
        for _ in 0..total_periods {
            for i in 0..p_len {
                let t = (i as f32) / (p_len as f32);
                let v = 0.3 * (std::f32::consts::TAU * 31.0 * t).sin()
                    + 0.2 * (std::f32::consts::TAU * 417.0 * t).cos();
                periodic.push(v);
            }
        }
        let coh_zero = r1_settled_period_coherence(&periodic, total_periods).unwrap();
        let warped = realign_fractional_kaiser64(&periodic, 0.0, -11.5, false);
        let coh_warped = r1_settled_period_coherence(&warped, total_periods).unwrap();
        assert!(coh_zero > 0.999_999 && coh_zero > coh_warped + 1.0e-4);
        assert!(r1_settled_period_coherence(&periodic, 2).is_none());
    }
}
