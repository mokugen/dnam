//! Complex spectral flatness, zero-phase dispersion, and narrowband-resonance classifiers plus
//! Pass-1 post-clip `[L_4 -> M_4 -> L_5]` + `1x` `T` reflection application helpers for the
//! Constructive Strip Booster (`ADR-0030`, `REQ-1.6`).

use crate::solver::model::SonaV5ModelF64;
use crate::solver::vector_fit::kautz_map::{
    project_coupled_modal_into_strip_l45_froissart_guarded, seed_octave_butterworth_strip_l45,
};
use crate::solver::vector_fit::{
    ErbSpectrum2048, ErbVectorFitResult, project_coupled_modal_into_strip_l45,
};

use super::super::wire_snap::set_strip_unity_passthrough;

/// Maximum peak-to-valley magnitude excursion (dB) across `80 Hz..14 kHz` for flat-zero-phase
/// classification.
const FLAT_MAX_MAG_SPAN_DB: f64 = 1.5;
/// Maximum polarity-invariant complex phase deviation (rad) relative to the `1 kHz` midband
/// reference across `80 Hz..14 kHz` (`< 0.25 rad` rejects `>= 0.2`-sample excess group delay and
/// Butterworth/all-pass phase dispersion).
const FLAT_MAX_PHASE_DEV_RAD: f64 = 0.25;

/// Minimum relative spectral weight (`0.15 * max_w`) required for a bin inside `80 Hz..14 kHz`
/// to count as excited during flat-zero-phase classification, ignoring unexcited noise-floor bins
/// on sparse multisine stimuli (`ADR-0030`, `REQ-1.6`).
const FLAT_EXCITED_MIN_WEIGHT_RATIO: f64 = 0.15;

const _: () = assert!(FLAT_MAX_MAG_SPAN_DB > 0.5 && FLAT_MAX_MAG_SPAN_DB < 3.0);
const _: () = assert!(FLAT_MAX_PHASE_DEV_RAD > 0.05 && FLAT_MAX_PHASE_DEV_RAD < 0.50);
const _: () = assert!(FLAT_EXCITED_MIN_WEIGHT_RATIO > 0.01 && FLAT_EXCITED_MIN_WEIGHT_RATIO < 0.50);

/// Applies a valid Pass-1 [`ErbVectorFitResult`] onto `model`: configures `Strip 0` pre-clip
/// `L_0..S_3` as unity pass-through, projects `(g0_lr, modal_biquads)` algebraically onto `Strip 0`
/// `[L_4 -> M_4 -> L_5]` + `w_ro_lr[8..28]`, and populates `model.t_reflections`.
pub(in crate::solver::booster) fn apply_post_modal_fit_to_model(
    model: &mut SonaV5ModelF64,
    fit: &ErbVectorFitResult,
) {
    if !fit.modal_valid {
        return;
    }
    set_strip_unity_passthrough(&mut model.strips[0]);
    project_coupled_modal_into_strip_l45(&mut model.strips[0], fit.g0_lr, &fit.modal_biquads);
    for (i, &t) in fit
        .t_reflections
        .iter()
        .enumerate()
        .take(model.t_reflections.len())
    {
        model.t_reflections[i] = t;
    }
    model.g_di_lr = [0.0, 0.0];
}

/// Returns `true` when `spec` is both spectrally flat (`< 1.5 dB` stereo RMS magnitude span) AND
/// polarity-invariantly near zero-phase (`|arg(H_c(f) * conj(H_c(f_ref)))| < 0.25 rad` relative to
/// the active midband reference bin closest to `1 kHz`) across `80 Hz..14 kHz` on all active
/// channels.
///
/// Rejects flat-magnitude phase-dispersive systems (such as Butterworth oversamplers, all-pass
/// phase networks, or unstripped fractional/integer group delays) so their causal poles and short
/// reflections remain preserved by Pass-1 vector fitting.
pub(in crate::solver::booster) fn spec_is_flat_zero_phase(spec: &ErbSpectrum2048) -> bool {
    let n = spec.freqs_hz.len().min(spec.h_l.len()).min(spec.h_r.len());
    let has_weights = spec.weights.len() >= n;
    let max_w = if has_weights {
        (0..n)
            .filter(|&i| (80.0..=14_000.0).contains(&spec.freqs_hz[i]))
            .map(|i| spec.weights[i])
            .filter(|w| w.is_finite() && *w > 0.0)
            .fold(0.0_f64, f64::max)
    } else {
        0.0
    };
    let w_thresh = if max_w > 0.0 {
        FLAT_EXCITED_MIN_WEIGHT_RATIO * max_w
    } else {
        0.0
    };
    let mut min_db = f64::INFINITY;
    let mut max_db = f64::NEG_INFINITY;
    let mut count = 0_usize;
    let mut ref_idx: Option<usize> = None;
    let mut ref_dist = f64::INFINITY;

    for i in 0..n {
        let f = spec.freqs_hz[i];
        if !(80.0..=14_000.0).contains(&f) {
            continue;
        }
        if max_w > 0.0 && (!spec.weights[i].is_finite() || spec.weights[i] < w_thresh) {
            continue;
        }
        let ml2 = spec.h_l[i][0] * spec.h_l[i][0] + spec.h_l[i][1] * spec.h_l[i][1];
        let mr2 = spec.h_r[i][0] * spec.h_r[i][0] + spec.h_r[i][1] * spec.h_r[i][1];
        let m2 = 0.5 * (ml2 + mr2);
        if m2 <= 1.0e-18 || !m2.is_finite() {
            continue;
        }
        let db = 10.0 * m2.log10();
        min_db = min_db.min(db);
        max_db = max_db.max(db);
        count += 1;
        let dist = (f / 1_000.0).ln().abs();
        if dist < ref_dist {
            ref_dist = dist;
            ref_idx = Some(i);
        }
    }
    if count < 8 || (max_db - min_db) >= FLAT_MAX_MAG_SPAN_DB {
        return false;
    }
    let Some(r_idx) = ref_idx else {
        return false;
    };
    let ref_l = spec.h_l[r_idx];
    let ref_r = spec.h_r[r_idx];
    let ref_l2 = ref_l[0] * ref_l[0] + ref_l[1] * ref_l[1];
    let ref_r2 = ref_r[0] * ref_r[0] + ref_r[1] * ref_r[1];
    let ref_max2 = ref_l2.max(ref_r2);
    if ref_max2 <= 1.0e-18 {
        return false;
    }
    let active_l = ref_l2 > 1.0e-6 * ref_max2;
    let active_r = ref_r2 > 1.0e-6 * ref_max2;

    for i in 0..n {
        let f = spec.freqs_hz[i];
        if !(80.0..=14_000.0).contains(&f) {
            continue;
        }
        if max_w > 0.0 && (!spec.weights[i].is_finite() || spec.weights[i] < w_thresh) {
            continue;
        }
        if active_l {
            let h = spec.h_l[i];
            let m2 = h[0] * h[0] + h[1] * h[1];
            if m2 > 1.0e-18 {
                let dot = h[0] * ref_l[0] + h[1] * ref_l[1];
                let cross = h[1] * ref_l[0] - h[0] * ref_l[1];
                if cross.atan2(dot).abs() >= FLAT_MAX_PHASE_DEV_RAD {
                    return false;
                }
            }
        }
        if active_r {
            let h = spec.h_r[i];
            let m2 = h[0] * h[0] + h[1] * h[1];
            if m2 > 1.0e-18 {
                let dot = h[0] * ref_r[0] + h[1] * ref_r[1];
                let cross = h[1] * ref_r[0] - h[0] * ref_r[1];
                if cross.atan2(dot).abs() >= FLAT_MAX_PHASE_DEV_RAD {
                    return false;
                }
            }
        }
    }
    true
}

/// Returns `true` when `spec` exhibits a genuine `> 6.0 dB` narrowband resonance peak above its
/// `±1`-octave local baseline across `40 Hz..16 kHz` (requiring `k < 0.35`, `Q > 2.86`).
pub(in crate::solver::booster) fn spec_has_narrowband_resonance(spec: &ErbSpectrum2048) -> bool {
    let n = spec.freqs_hz.len().min(spec.h_l.len()).min(spec.h_r.len());
    if n < 16 {
        return false;
    }
    let mut raw_db = Vec::with_capacity(n);
    for i in 0..n {
        let m2 = 0.5
            * (spec.h_l[i][0] * spec.h_l[i][0]
                + spec.h_l[i][1] * spec.h_l[i][1]
                + spec.h_r[i][0] * spec.h_r[i][0]
                + spec.h_r[i][1] * spec.h_r[i][1]);
        raw_db.push(10.0 * m2.max(1.0e-18).log10());
    }
    // 3-bin median suppresses single-bin FFT leakage spikes while preserving Q <= 20 resonances.
    let mut smooth = vec![0.0_f64; n];
    for i in 0..n {
        let a = raw_db[i.saturating_sub(1)];
        let b = raw_db[i];
        let c = raw_db[(i + 1).min(n - 1)];
        smooth[i] = a.max(b).min(b.max(c)).min(a.max(c));
    }
    for i in 0..n {
        let f = spec.freqs_hz[i];
        if !(40.0..=16_000.0).contains(&f) {
            continue;
        }
        let (mut lo_sum, mut lo_cnt) = (0.0_f64, 0_usize);
        let (mut hi_sum, mut hi_cnt) = (0.0_f64, 0_usize);
        for j in 0..n {
            let fj = spec.freqs_hz[j];
            if fj >= 0.45 * f && fj <= 0.60 * f {
                lo_sum += smooth[j];
                lo_cnt += 1;
            } else if fj >= 1.65 * f && fj <= 2.20 * f {
                hi_sum += smooth[j];
                hi_cnt += 1;
            }
        }
        if lo_cnt >= 1 && hi_cnt >= 1 {
            let base = (lo_sum / (lo_cnt as f64)).max(hi_sum / (hi_cnt as f64));
            if smooth[i] - base > 6.0 {
                return true;
            }
        }
    }
    false
}

/// Applies Pass-1 [`ErbVectorFitResult`] onto `model`, substituting octave-staggered critically
/// damped Butterworth `[L_4, L_5]` poles on flat zero-phase `H_post` parametric (`has_controls`)
/// boards and pruning Froissart-doublet cancellation modes on colored or phase-dispersive
/// parametric boards while keeping pure `P == 0` LTI projections algebraically exact.
pub(in crate::solver::booster) fn apply_post_modal_fit_for_model(
    model: &mut SonaV5ModelF64,
    fit: &mut ErbVectorFitResult,
    raw_post_spec: &ErbSpectrum2048,
    has_controls: bool,
) {
    if !fit.modal_valid {
        return;
    }
    if !has_controls {
        apply_post_modal_fit_to_model(model, fit);
        return;
    }
    set_strip_unity_passthrough(&mut model.strips[0]);
    if spec_is_flat_zero_phase(raw_post_spec) {
        // Discarding co-fitted modal poles on a flat zero-phase `< 1.5 dB` spectrum must also
        // clear co-fitted short-lag `t_reflections` and `er_pool` so orphaned cancellation taps
        // cannot inject comb ripple into a flat memoryless parametric circuit.
        seed_octave_butterworth_strip_l45(&mut model.strips[0], fit.g0_lr);
        model.t_reflections.fill(Default::default());
        fit.t_reflections.fill(Default::default());
        fit.er_pool.clear();
    } else {
        project_coupled_modal_into_strip_l45_froissart_guarded(
            &mut model.strips[0],
            fit.g0_lr,
            &fit.modal_biquads,
        );
        for (i, &t) in fit
            .t_reflections
            .iter()
            .enumerate()
            .take(model.t_reflections.len())
        {
            model.t_reflections[i] = t;
        }
    }
    model.g_di_lr = [0.0, 0.0];
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use super::*;

    fn make_spec_from_fn(sr: f64, f_h: impl Fn(f64) -> ([f64; 2], [f64; 2])) -> ErbSpectrum2048 {
        let freqs: Vec<f64> = (0..128)
            .map(|k| 30.0 * (18_000.0 / 30.0_f64).powf((k as f64) / 127.0))
            .collect();
        let mut h_l = Vec::with_capacity(freqs.len());
        let mut h_r = Vec::with_capacity(freqs.len());
        for &f in &freqs {
            let (l, r) = f_h(f);
            h_l.push(l);
            h_r.push(r);
        }
        ErbSpectrum2048 {
            sample_rate_hz: sr,
            freqs_hz: freqs,
            h_l,
            h_r,
            weights: vec![1.0; 128],
            ir_l: Vec::new(),
            ir_r: Vec::new(),
        }
    }

    #[test]
    fn test_spec_is_flat_zero_phase_accepts_positive_and_inverted_rejects_dispersion() {
        let sr = 48_000.0;
        let pos_flat = make_spec_from_fn(sr, |_| ([0.65, 0.0], [0.65, 0.0]));
        assert!(spec_is_flat_zero_phase(&pos_flat));

        // Polarity-inverted zero-phase flat gain (`-0.65`) must also classify as flat zero-phase.
        let inv_flat = make_spec_from_fn(sr, |_| ([-0.65, 0.0], [-0.65, 0.0]));
        assert!(spec_is_flat_zero_phase(&inv_flat));

        // Flat magnitude with 2-sample group delay (Butterworth oversampler) must be rejected.
        let delay_2samp = make_spec_from_fn(sr, |f| {
            let phi = -2.0 * TAU * f / sr;
            let c = [0.65 * phi.cos(), 0.65 * phi.sin()];
            (c, c)
        });
        assert!(!spec_is_flat_zero_phase(&delay_2samp));

        // First-order all-pass (`|H(f)| == 1.0`, phase shifts 0 -> -pi around 1 kHz) must be rejected.
        let allpass_1k = make_spec_from_fn(sr, |f| {
            let r = f / 1_000.0;
            let denom = 1.0 + r * r;
            let h = [(1.0 - r * r) / denom, (-2.0 * r) / denom];
            (h, h)
        });
        assert!(!spec_is_flat_zero_phase(&allpass_1k));

        // Magnitude-colored 6 kHz lowpass must be rejected.
        let lp_6k = make_spec_from_fn(sr, |f| {
            let r = f / 6_000.0;
            let denom = 1.0 + r * r;
            let h = [1.0 / denom, -r / denom];
            (h, h)
        });
        assert!(!spec_is_flat_zero_phase(&lp_6k));

        // Sparse-weight multisine: excited bins are flat zero-phase while unexcited low-weight
        // bins carry noisy IMD magnitude/phase -> must still classify as flat zero-phase.
        let mut sparse_flat = make_spec_from_fn(sr, |_| ([0.65, 0.0], [0.65, 0.0]));
        for i in 0..sparse_flat.freqs_hz.len() {
            if i % 6 == 0 {
                sparse_flat.weights[i] = 1.0;
            } else {
                sparse_flat.weights[i] = 1.0e-3;
                sparse_flat.h_l[i] = [-0.08, 0.42];
                sparse_flat.h_r[i] = [-0.08, 0.42];
            }
        }
        assert!(spec_is_flat_zero_phase(&sparse_flat));

        // Edge guards: unweighted flat spectrum, silent spectrum, right-channel phase dispersion,
        // narrowband resonance peak, and invalid Pass-1 modal no-op.
        let mut no_w = pos_flat.clone();
        no_w.weights.clear();
        assert!(spec_is_flat_zero_phase(&no_w));
        let silent = make_spec_from_fn(sr, |_| ([0.0, 0.0], [0.0, 0.0]));
        assert!(!spec_is_flat_zero_phase(&silent));
        let r_disp = make_spec_from_fn(sr, |f| {
            let phi = -2.0 * TAU * f / sr;
            ([0.65, 0.0], [0.65 * phi.cos(), 0.65 * phi.sin()])
        });
        assert!(!spec_is_flat_zero_phase(&r_disp));

        let resonant = make_spec_from_fn(sr, |f| {
            let peak = if (f - 1_200.0).abs() < 120.0 {
                4.0
            } else {
                1.0
            };
            ([peak, 0.0], [peak, 0.0])
        });
        assert!(spec_has_narrowband_resonance(&resonant));
        assert!(!spec_has_narrowband_resonance(&ErbSpectrum2048 {
            sample_rate_hz: sr,
            freqs_hz: vec![100.0; 4],
            h_l: vec![[1.0, 0.0]; 4],
            h_r: vec![[1.0, 0.0]; 4],
            weights: vec![1.0; 4],
            ir_l: Vec::new(),
            ir_r: Vec::new(),
        }));
    }
}
