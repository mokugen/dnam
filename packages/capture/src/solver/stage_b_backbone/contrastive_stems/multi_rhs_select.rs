#![forbid(unsafe_code)]
//! Audio-only diverse shared-`INPC` stem selection for Stage B Multi-RHS `VarPro` backbone
//! co-training (`ADR-0030`, `REQ-1.6`, `REQ-1.9`, `ref[train.pipeline.backbone-trajectory-opt]`).
//!
//! Selects up to [`MAX_MULTI_RHS_AUX_STEMS`] (`3`) distinct stationary off-pivot stems alongside
//! `ReferencePivot` (`K_rep <= 4`) maximizing:
//! 1. Harmonic / nonlinear distortion (`StemPhysicsProfile::nonlinear_ratio`),
//! 2. Crest-factor and dynamic envelope excursion relative to `ReferencePivot`, and
//! 3. `36`-ERB spectral shape distance from `ReferencePivot`.

use dnam_train::{
    AfarsControlStem, MAX_MULTI_RHS_AUX_STEMS, MultiRhsAuxStem, analyze_stem_physics_profile,
};

use super::super::stat_helpers::shift_target_right_by_pdc;
use super::ContrastiveStemAudio;

/// Upper bound on candidate stems evaluated per Stage B invocation (`< 12 ms` total).
const MAX_MULTI_RHS_CANDIDATES: usize = 24;
/// Bounded slice length passed to `analyze_stem_physics_profile` (`< 12_288` avoids slow LFO/Op-P
/// scans while preserving full `BLA`/`ERB-36`/nonlinearity/crest fidelity in `< 0.5 ms`/stem).
const PROFILE_PROBE_MAX_FRAMES: usize = 8_192;
/// Minimum non-silent RMS ratio relative to `ReferencePivot` so muted kill-switch stems never
/// pollute shared `M_0..M_4` Multi-RHS co-training gradients.
const MIN_NON_SILENT_RMS_RATIO: f64 = 1.0e-3;
/// Minimum absolute target RMS floor (`-120 dBFS`) preventing division by zero on silent pivots.
const MIN_ABS_RMS_FLOOR: f64 = 1.0e-6;
/// Window duration (`10 ms`) for fast full-window RMS dynamic-range spread scoring.
const DYNAMICS_WINDOW_SEC: f64 = 0.010;

const _: () = assert!(
    MAX_MULTI_RHS_AUX_STEMS == 3
        && MAX_MULTI_RHS_CANDIDATES >= MAX_MULTI_RHS_AUX_STEMS
        && PROFILE_PROBE_MAX_FRAMES < 12_288
        && PROFILE_PROBE_MAX_FRAMES >= 512
);

/// Audio context describing the active Stage B `ReferencePivot` fit window.
pub(in crate::solver::stage_b_backbone) struct MultiRhsSelectionInput<'a> {
    /// Dry Left channel aligned to `fit_start..fit_start + fit_samples`.
    pub(in crate::solver::stage_b_backbone) dry_l: &'a [f64],
    /// Dry Right channel aligned to `fit_start..fit_start + fit_samples`.
    pub(in crate::solver::stage_b_backbone) dry_r: &'a [f64],
    /// Unshifted (`0`-PDC) `ReferencePivot` wet Left channel of length `fit_samples`.
    pub(in crate::solver::stage_b_backbone) pivot_l_phys: &'a [f64],
    /// Unshifted (`0`-PDC) `ReferencePivot` wet Right channel of length `fit_samples`.
    pub(in crate::solver::stage_b_backbone) pivot_r_phys: &'a [f64],
    /// Host sample rate in Hz (`48_000.0` canonical).
    pub(in crate::solver::stage_b_backbone) sample_rate_hz: f64,
    /// `true` for mono outputs (`target_r` mirrors `target_l`).
    pub(in crate::solver::stage_b_backbone) mono_out: bool,
    /// Starting sample index of the Stage B fit window inside each stem's `wet_lr` coreset.
    pub(in crate::solver::stage_b_backbone) fit_start: usize,
    /// Number of host samples in the Stage B fit window.
    pub(in crate::solver::stage_b_backbone) fit_samples: usize,
    /// Warmup host frames skipped when scoring audio observables.
    pub(in crate::solver::stage_b_backbone) warmup: usize,
    /// Core PDC right-shift applied to `ReferencePivot` targets (`TRAIN_CORE_PDC_LIVE_2X`).
    pub(in crate::solver::stage_b_backbone) pdc_samples: usize,
}

struct ScoredCandidate<'a> {
    stem: &'a ContrastiveStemAudio,
    nonlinearity: f64,
    crest_dynamics: f64,
    spectral_dist: f64,
}

fn stereo_rms(l: &[f64], r: &[f64]) -> f64 {
    let n = l.len().min(r.len());
    if n == 0 {
        return 0.0;
    }
    let sum_sq: f64 = l[..n]
        .iter()
        .zip(&r[..n])
        .map(|(&a, &b)| 0.5 * (a * a + b * b))
        .sum();
    (sum_sq / (n as f64)).sqrt()
}

/// Computes `(crest_factor, rms_spread_db)` over `l`/`r` using `10 ms` non-overlapping windows so
/// `Regime 2` staircase compression, limiting, and gating excursions are captured in `O(N)`.
fn compute_crest_and_envelope_spread_db(l: &[f64], r: &[f64], sr_hz: f64) -> (f64, f64) {
    let n = l.len().min(r.len());
    if n < 32 {
        return (1.0, 0.0);
    }
    let mut sum_sq = 0.0_f64;
    let mut peak = 0.0_f64;
    for i in 0..n {
        let a = l[i].abs();
        let b = r[i].abs();
        sum_sq += 0.5 * (a * a + b * b);
        peak = peak.max(a).max(b);
    }
    let rms = (sum_sq / (n as f64)).sqrt();
    let crest = if rms > MIN_ABS_RMS_FLOOR {
        (peak / rms).clamp(1.0, 100.0)
    } else {
        1.0
    };

    let win = ((sr_hz.max(8_000.0) * DYNAMICS_WINDOW_SEC).round() as usize).clamp(32, n);
    let num_wins = n / win;
    if num_wins < 2 {
        return (crest, 0.0);
    }
    let mut win_db = Vec::with_capacity(num_wins);
    for w in 0..num_wins {
        let off = w * win;
        let w_rms = stereo_rms(&l[off..off + win], &r[off..off + win]);
        win_db.push(20.0 * (w_rms + MIN_ABS_RMS_FLOOR).log10());
    }
    let mean_db = win_db.iter().sum::<f64>() / (win_db.len() as f64);
    let var_db = win_db
        .iter()
        .map(|&v| {
            let d = v - mean_db;
            d * d
        })
        .sum::<f64>()
        / (win_db.len() as f64);
    (crest, var_db.sqrt())
}

/// Computes `36`-ERB spectral distance from `ReferencePivot`: prioritizes mean-centered spectral
/// shape/tilt changes (`Tone`/`EQ`/`Cab` modes) over pure scalar volume offsets.
fn erb36_spectral_distance_db(pivot_db: &[f64; 36], cand_db: &[f64; 36]) -> f64 {
    let mean_p = pivot_db.iter().sum::<f64>() / 36.0;
    let mean_c = cand_db.iter().sum::<f64>() / 36.0;
    let shape_mse = (0..36)
        .map(|b| {
            let d = (cand_db[b] - mean_c) - (pivot_db[b] - mean_p);
            d * d
        })
        .sum::<f64>()
        / 36.0;
    shape_mse.sqrt() + 0.15 * (mean_c - mean_p).abs()
}

fn mk_probe_stem<'a>(
    stem_index: u16,
    is_reference_pivot: bool,
    dry_l: &'a [f64],
    dry_r: &'a [f64],
    target_l: &'a [f64],
    target_r: &'a [f64],
) -> AfarsControlStem<'a> {
    AfarsControlStem {
        stem_index,
        is_reference_pivot,
        is_sweep: false,
        enabled: true,
        stem_weight: 1.0,
        switch_opts: [0; 16],
        u_norm: [0.0; 16],
        dry_l,
        dry_r,
        target_l,
        target_r,
        sweep_windows: &[],
        freeze_hold_window: None,
    }
}

fn pick_best_remaining<F>(
    candidates: &[ScoredCandidate<'_>],
    used: &[bool],
    score: F,
) -> Option<usize>
where
    F: Fn(&ScoredCandidate<'_>) -> f64,
{
    let mut best: Option<(usize, f64)> = None;
    for (idx, cand) in candidates.iter().enumerate() {
        if used[idx] {
            continue;
        }
        let s = score(cand);
        if !s.is_finite() {
            continue;
        }
        let replace = match best {
            None => true,
            Some((best_idx, best_s)) => {
                s > best_s || (s == best_s && cand.stem.stem_id < candidates[best_idx].stem.stem_id)
            }
        };
        if replace {
            best = Some((idx, s));
        }
    }
    best.map(|(idx, _)| idx)
}

/// Selects up to [`MAX_MULTI_RHS_AUX_STEMS`] (`3`) diverse, non-silent stationary off-pivot
/// shared-`INPC` stems (`K_rep <= 4` including `ReferencePivot`) using purely audio observables
/// (`0` control-name or fixture-name heuristics, permutation-invariant over `contrastive_stems`).
#[must_use]
pub(in crate::solver::stage_b_backbone) fn select_diverse_multi_rhs_stems(
    input: &MultiRhsSelectionInput<'_>,
    contrastive_stems: &[ContrastiveStemAudio],
) -> Vec<MultiRhsAuxStem> {
    let n = input
        .fit_samples
        .min(input.dry_l.len())
        .min(input.dry_r.len())
        .min(input.pivot_l_phys.len())
        .min(input.pivot_r_phys.len());
    let warmup = input.warmup.min(n.saturating_sub(1));
    if contrastive_stems.is_empty() || n <= warmup.saturating_add(64) {
        return Vec::new();
    }

    let required_end = input.fit_start.saturating_add(n);
    let is_stereo = !input.mono_out;
    let probe_start = warmup;
    let probe_end = (probe_start + PROFILE_PROBE_MAX_FRAMES).min(n);

    // Sort candidate references deterministically by `stem_id` so registry permutation yields
    // `0-ULP` identical Multi-RHS stem selection.
    let mut ordered: Vec<&ContrastiveStemAudio> = contrastive_stems
        .iter()
        .filter(|s| s.wet_lr.len() >= required_end)
        .collect();
    ordered.sort_by(|a, b| a.stem_id.cmp(&b.stem_id));
    ordered.truncate(MAX_MULTI_RHS_CANDIDATES);
    if ordered.is_empty() {
        return Vec::new();
    }

    let pivot_rms = stereo_rms(
        &input.pivot_l_phys[warmup..n],
        &input.pivot_r_phys[warmup..n],
    );
    let min_cand_rms = (pivot_rms * MIN_NON_SILENT_RMS_RATIO).max(MIN_ABS_RMS_FLOOR);
    let (dry_crest, _) = compute_crest_and_envelope_spread_db(
        &input.dry_l[warmup..n],
        &input.dry_r[warmup..n],
        input.sample_rate_hz,
    );
    let (pivot_crest, pivot_spread_db) = compute_crest_and_envelope_spread_db(
        &input.pivot_l_phys[warmup..n],
        &input.pivot_r_phys[warmup..n],
        input.sample_rate_hz,
    );
    let pivot_crest_ratio = (pivot_crest / dry_crest.max(1.0)).clamp(0.1, 10.0);

    let pivot_probe = mk_probe_stem(
        0,
        true,
        &input.dry_l[probe_start..probe_end],
        &input.dry_r[probe_start..probe_end],
        &input.pivot_l_phys[probe_start..probe_end],
        &input.pivot_r_phys[probe_start..probe_end],
    );
    let pivot_profile = analyze_stem_physics_profile(&pivot_probe, input.sample_rate_hz, is_stereo);

    let mut scored: Vec<ScoredCandidate<'_>> = Vec::with_capacity(ordered.len());
    let mut scratch_l = vec![0.0_f64; n];
    let mut scratch_r = vec![0.0_f64; n];

    for (idx, stem) in ordered.into_iter().enumerate() {
        let slice = &stem.wet_lr[input.fit_start..required_end];
        let mut all_finite = true;
        for (i, &[l, r]) in slice.iter().enumerate() {
            if !l.is_finite() || (!input.mono_out && !r.is_finite()) {
                all_finite = false;
                break;
            }
            let lf = f64::from(l);
            scratch_l[i] = lf;
            scratch_r[i] = if input.mono_out { lf } else { f64::from(r) };
        }
        if !all_finite {
            continue;
        }
        let cand_rms = stereo_rms(&scratch_l[warmup..n], &scratch_r[warmup..n]);
        if !cand_rms.is_finite() || cand_rms < min_cand_rms {
            continue;
        }

        let probe_stem = mk_probe_stem(
            (idx + 1) as u16,
            false,
            &input.dry_l[probe_start..probe_end],
            &input.dry_r[probe_start..probe_end],
            &scratch_l[probe_start..probe_end],
            &scratch_r[probe_start..probe_end],
        );
        let profile = analyze_stem_physics_profile(&probe_stem, input.sample_rate_hz, is_stereo);

        let (cand_crest, cand_spread_db) = compute_crest_and_envelope_spread_db(
            &scratch_l[warmup..n],
            &scratch_r[warmup..n],
            input.sample_rate_hz,
        );
        let cand_crest_ratio = (cand_crest / dry_crest.max(1.0)).clamp(0.1, 10.0);

        let nonlinearity =
            profile.nonlinear_ratio + 0.10 * (1.0 - profile.linear_coherence).max(0.0);
        // Weight windowed RMS dynamic-range excursion (invariant to LTI tone filters) alongside
        // peak-to-RMS crest deviation so genuine compressors/gates beat LTI HPF phase shifts.
        let crest_dynamics = 0.5 * (cand_crest_ratio.ln() - pivot_crest_ratio.ln()).abs()
            + 0.25 * (profile.crest_ratio.ln() - pivot_profile.crest_ratio.ln()).abs()
            + 0.35 * (cand_spread_db - pivot_spread_db).abs();
        let spectral_dist =
            erb36_spectral_distance_db(&pivot_profile.erb36_mag_db, &profile.erb36_mag_db);

        scored.push(ScoredCandidate {
            stem,
            nonlinearity,
            crest_dynamics,
            spectral_dist,
        });
    }

    if scored.is_empty() {
        return Vec::new();
    }

    let mut used = vec![false; scored.len()];
    let mut picked: Vec<&ContrastiveStemAudio> = Vec::with_capacity(MAX_MULTI_RHS_AUX_STEMS);

    // Slot 1: peak harmonic / nonlinear excursion; Slot 2: peak crest/dynamics excursion;
    // Slot 3: peak 36-ERB spectral shape distance from `ReferencePivot`.
    let selectors: [fn(&ScoredCandidate<'_>) -> f64; 3] = [
        |c| c.nonlinearity,
        |c| c.crest_dynamics,
        |c| c.spectral_dist,
    ];
    for selector in selectors {
        if picked.len() >= MAX_MULTI_RHS_AUX_STEMS {
            break;
        }
        if let Some(best_idx) = pick_best_remaining(&scored, &used, selector) {
            used[best_idx] = true;
            picked.push(scored[best_idx].stem);
        }
    }

    picked
        .into_iter()
        .map(|stem| {
            let slice = &stem.wet_lr[input.fit_start..required_end];
            let tl_phys: Vec<f64> = slice.iter().map(|lr| f64::from(lr[0])).collect();
            let tr_phys: Vec<f64> = slice
                .iter()
                .map(|lr| f64::from(if input.mono_out { lr[0] } else { lr[1] }))
                .collect();
            MultiRhsAuxStem {
                target_l: shift_target_right_by_pdc(&tl_phys, input.pdc_samples),
                target_r: shift_target_right_by_pdc(&tr_phys, input.pdc_samples),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use super::super::super::stat_helpers::TRAIN_CORE_PDC_LIVE_2X;
    use super::*;

    fn build_two_level_multisine(n: usize, sr: f64) -> Vec<f64> {
        let freqs = [110.0_f64, 247.0, 523.0, 1_175.0, 2_489.0, 4_978.0];
        (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                // Smoothly ramped two-level amplitude envelope (matching real R2 staircase ramps)
                // so compressor/limiter dynamics diverge without discontinuous Nyquist clicks.
                let env = 0.56 + 0.44 * (TAU * 2.0 * (i as f64) / (n as f64)).cos();
                let mut s = 0.0_f64;
                for (k, &f) in freqs.iter().enumerate() {
                    s += (0.24 / (1.0 + 0.1 * (k as f64))) * (TAU * f * t + 0.7 * (k as f64)).sin();
                }
                (env * s).clamp(-0.98, 0.98)
            })
            .collect()
    }

    fn mk_stem(stem_id: &str, l: &[f64], r: &[f64]) -> ContrastiveStemAudio {
        let wet_lr = l
            .iter()
            .zip(r)
            .map(|(&a, &b)| [a as f32, b as f32])
            .collect();
        ContrastiveStemAudio {
            stem_id: stem_id.to_owned(),
            phys_controls: vec![0.5],
            wet_lr,
        }
    }

    #[test]
    fn test_select_diverse_multi_rhs_stems_picks_nl_dynamics_spectral_and_is_permutation_invariant()
    {
        let sr = 48_000.0;
        let n = 4_096_usize;
        let warmup = 64_usize;
        let dry = build_two_level_multisine(n, sr);
        let pivot: Vec<f64> = dry.iter().map(|&x| 0.65 * x).collect();

        // Clean duplicate of pivot (low NL, low crest delta, low spectral dist).
        let clean_dup = mk_stem("stem_clean", &pivot, &pivot);
        // Muted kill-switch stem (must be filtered out).
        let muted = mk_stem("stem_muted", &vec![0.0; n], &vec![0.0; n]);
        // Heavy full-wave rectifier / fuzz clipper (dominates nonlinearity).
        let nl_sig: Vec<f64> = dry
            .iter()
            .map(|&x| (6.0 * x).tanh() + 0.45 * (3.0 * x).abs() - 0.15)
            .collect();
        let nl_stem = mk_stem("stem_fuzz", &nl_sig, &nl_sig);
        // Slow-RMS AGC leveling compressor (low harmonic distortion, strong crest &
        // envelope spread collapse across the 1.0 vs 0.12 staircase).
        let mut comp_sig = vec![0.0_f64; n];
        let mut env = 0.05_f64;
        for i in 0..n {
            let x = dry[i];
            env = 0.992 * env + 0.008 * x.abs();
            let gain = 0.22 / (env + 0.03);
            comp_sig[i] = (gain * x).clamp(-0.95, 0.95);
        }
        let dyn_stem = mk_stem("stem_comp", &comp_sig, &comp_sig);
        // Steep 1-pole high-pass bright tilt (pure linear, strong ERB-36 spectral
        // shape shift relative to flat pivot).
        let mut bright_sig = vec![0.0_f64; n];
        let mut prev = 0.0_f64;
        for i in 0..n {
            bright_sig[i] = 0.85 * (dry[i] - prev);
            prev = dry[i];
        }
        let spec_stem = mk_stem("stem_bright", &bright_sig, &bright_sig);
        // Truncated stem shorter than `fit_samples` (must be skipped).
        let short_stem = mk_stem("stem_short", &pivot[..n / 2], &pivot[..n / 2]);

        let input = MultiRhsSelectionInput {
            dry_l: &dry,
            dry_r: &dry,
            pivot_l_phys: &pivot,
            pivot_r_phys: &pivot,
            sample_rate_hz: sr,
            mono_out: false,
            fit_start: 0,
            fit_samples: n,
            warmup,
            pdc_samples: TRAIN_CORE_PDC_LIVE_2X,
        };

        let cands = vec![
            clean_dup.clone(),
            muted.clone(),
            nl_stem.clone(),
            dyn_stem.clone(),
            spec_stem.clone(),
            short_stem.clone(),
        ];
        let selected = select_diverse_multi_rhs_stems(&input, &cands);
        assert_eq!(selected.len(), MAX_MULTI_RHS_AUX_STEMS);

        // Verify exact PDC right-shift alignment and expected slot picks `[nl, dyn, spec]`.
        let expected_nl = shift_target_right_by_pdc(
            &nl_stem
                .wet_lr
                .iter()
                .map(|lr| f64::from(lr[0]))
                .collect::<Vec<_>>(),
            TRAIN_CORE_PDC_LIVE_2X,
        );
        let expected_dyn = shift_target_right_by_pdc(
            &dyn_stem
                .wet_lr
                .iter()
                .map(|lr| f64::from(lr[0]))
                .collect::<Vec<_>>(),
            TRAIN_CORE_PDC_LIVE_2X,
        );
        let expected_spec = shift_target_right_by_pdc(
            &spec_stem
                .wet_lr
                .iter()
                .map(|lr| f64::from(lr[0]))
                .collect::<Vec<_>>(),
            TRAIN_CORE_PDC_LIVE_2X,
        );
        assert_eq!(selected[0].target_l, expected_nl);
        assert_eq!(selected[1].target_l, expected_dyn);
        assert_eq!(selected[2].target_l, expected_spec);
        for stem in &selected {
            assert_eq!(stem.target_l.len(), n);
            assert_eq!(stem.target_r.len(), n);
            assert!(
                stem.target_l[..TRAIN_CORE_PDC_LIVE_2X]
                    .iter()
                    .all(|&v| v == 0.0)
            );
        }

        // Permuting candidate order must yield `0-ULP` identical selections.
        let permuted = vec![short_stem, spec_stem, muted, dyn_stem, clean_dup, nl_stem];
        let selected_perm = select_diverse_multi_rhs_stems(&input, &permuted);
        assert_eq!(selected_perm.len(), selected.len());
        for (a, b) in selected.iter().zip(&selected_perm) {
            assert_eq!(a.target_l, b.target_l);
            assert_eq!(a.target_r, b.target_r);
        }
    }

    #[test]
    fn test_select_diverse_multi_rhs_stems_handles_empty_fewer_than_3_nonfinite_and_mono_out() {
        let sr = 48_000.0;
        let n = 1_024_usize;
        let dry = build_two_level_multisine(n, sr);
        let pivot: Vec<f64> = dry.iter().map(|&x| 0.5 * x).collect();
        let input_mono = MultiRhsSelectionInput {
            dry_l: &dry,
            dry_r: &dry,
            pivot_l_phys: &pivot,
            pivot_r_phys: &pivot,
            sample_rate_hz: sr,
            mono_out: true,
            fit_start: 0,
            fit_samples: n,
            warmup: 32,
            pdc_samples: TRAIN_CORE_PDC_LIVE_2X,
        };

        assert!(select_diverse_multi_rhs_stems(&input_mono, &[]).is_empty());

        let mut bad_nan = mk_stem("stem_nan", &pivot, &pivot);
        bad_nan.wet_lr[100][0] = f32::NAN;
        let valid_only = mk_stem(
            "stem_valid",
            &dry.iter().map(|&x| (2.5 * x).tanh()).collect::<Vec<_>>(),
            &dry.iter().map(|&x| -0.4 * x).collect::<Vec<_>>(),
        );
        let picked = select_diverse_multi_rhs_stems(&input_mono, &[bad_nan, valid_only]);
        assert_eq!(picked.len(), 1);
        assert_eq!(picked[0].target_l, picked[0].target_r);
    }
}
