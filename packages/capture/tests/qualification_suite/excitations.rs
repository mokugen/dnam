#![forbid(unsafe_code)]
//! Deterministic unseen holdout waveform synthesis (including `-24..-36 dBFS` quiet probes),
//! captured & audited control-domain extraction (`[CLAMP-RANGE]`, `[CLAMP-SWITCH]`,
//! `[CLAMP-CORNER]`), and symmetric `L4` (single-knob `\|u - u_0\|_0 = 1`) and `L6`
//! (multi-knob `\|u - u_0\|_0 >= 2`) operating-point & `MODE_A_SWEEP` trajectory builders
//! (`ADR-0030`, `psychoacoustic_quality_and_tiers.md` §4).

use core::ops::Range;
use std::collections::BTreeMap;
use std::f64::consts::TAU;

use dnam_capture::metrics::canonical_ltas_33_centers_hz;
use dnam_capture::proj::DnamProjManifest;
use dnam_capture::proj::bundle::DnamProjView;
use dnam_capture::proj::capsules::verify_proj_stmc_capsule;
use dnam_capture::proj::directory::ProjChunkKind;
use dnam_capture::solver::default_origin_control_values;
use dnam_capture::stimulus::TopologyProbeMode;
use dnam_capture::stimulus::waveforms::{
    deterministic_seed_256, synthesize_a5_musical_transient_coreset,
};
use dnam_engine::schema::{ControlKind, ControlSchemaDef};

/// `-24 dBFS` linear RMS ceiling (`10^(-24/20)`) for the `L2` quiet probe (`psychoacoustic_quality_and_tiers.md` §1.2, §4).
const QUIET_PROBE_RMS_HI_24DBFS: f64 = 0.063_095_734_448_019_33;

/// `-36 dBFS` linear RMS floor (`10^(-36/20)`) for the `L2` quiet probe (`psychoacoustic_quality_and_tiers.md` §1.2, §4).
const QUIET_PROBE_RMS_LO_36DBFS: f64 = 0.015_848_931_924_611_134;

const _: () = assert!(
    QUIET_PROBE_RMS_LO_36DBFS > 0.01 && QUIET_PROBE_RMS_HI_24DBFS > QUIET_PROBE_RMS_LO_36DBFS
);

/// Single out-of-sample parametric operating point or `MODE_A_SWEEP` trajectory evaluated in `L4` or `L6`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct OutOfSampleControlCase {
    /// Human-readable label for logs and failure diagnostics.
    pub label: String,
    /// Number of controls departing from `ReferencePivot` (`1` for `L4`, `>= 2` for `L6`).
    pub active_control_arity: usize,
    /// True when this case carries a continuous `[P][num_frames]` `MODE_A_SWEEP` trajectory.
    pub is_continuous_sweep: bool,
    /// True when at least one discrete switch departs from its `ReferencePivot` default index.
    pub flips_switch: bool,
    /// Stationary `[range..., switch_idx...]` control vector (or frame-0 initial vector for sweeps).
    pub control_values: Vec<f32>,
    /// Optional `[P][num_frames]` continuous `MODE_A_SWEEP` trajectory.
    pub control_trajectories: Option<Vec<Vec<f32>>>,
}

/// Captured and Phase-1 audited control-space bounds extracted directly from a trained `.dnam-proj`.
#[derive(Clone, Debug)]
pub(crate) struct AuditedControlDomain {
    /// Ordered schema entries (`len == P`).
    pub schema: Vec<ControlSchemaDef>,
    /// `ReferencePivot` control values (`u_0`, `len == P`).
    pub star_values: Vec<f32>,
    /// Schema indices of continuous `ControlKind::Range` controls.
    pub range_indices: Vec<usize>,
    /// Schema indices of discrete `ControlKind::Switch` controls.
    pub switch_indices: Vec<usize>,
    /// Sorted distinct observed physical/normalized knots per schema control (`len == P`).
    pub observed_knots: Vec<Vec<f32>>,
    /// Observed active switch option indices per schema control (`empty` for range controls).
    pub active_switch_options: Vec<Vec<usize>>,
}

pub(crate) fn parse_manifest_stem_controls(
    manifest: &DnamProjManifest,
    controls_meta: &BTreeMap<String, serde_json::Value>,
    fallback_star: &[f32],
) -> Vec<f32> {
    manifest
        .base
        .controls_schema
        .iter()
        .enumerate()
        .map(|(idx, ctrl)| {
            let fallback = fallback_star.get(idx).copied().unwrap_or(0.0);
            let Some(val) = controls_meta.get(&ctrl.id) else {
                return fallback;
            };
            match ctrl.kind {
                ControlKind::Range => val
                    .as_f64()
                    .filter(|v| v.is_finite())
                    .map_or(fallback, |v| v as f32),
                ControlKind::Switch => {
                    if let Some(s) = val.as_str() {
                        ctrl.declared_options
                            .as_ref()
                            .and_then(|opts| opts.iter().position(|o| o == s))
                            .map_or(fallback, |i| i as f32)
                    } else {
                        val.as_u64().map_or(fallback, |i| i as f32)
                    }
                }
            }
        })
        .collect()
}

impl AuditedControlDomain {
    /// Extracts exact captured knots, `safe_clamped_range`, `active_options`, and
    /// `conditional_bounds` (`[CLAMP-CORNER]`) from a trained `.dnam-proj` view.
    #[must_use]
    pub(crate) fn from_proj_view(proj_view: &DnamProjView<'_>) -> Self {
        let manifest = &proj_view.manifest;
        let schema = manifest.base.controls_schema.clone();
        let p_count = schema.len();
        let default_values = default_origin_control_values(manifest);
        let star_values = manifest
            .stems_registry
            .iter()
            .find(|s| s.enabled && s.is_reference_pivot)
            .map_or_else(
                || default_values.clone(),
                |s| parse_manifest_stem_controls(manifest, &s.controls_meta, &default_values),
            );
        let mut range_indices = Vec::new();
        let mut switch_indices = Vec::new();
        let mut observed_knots = vec![Vec::new(); p_count];
        let mut active_switch_options = vec![Vec::new(); p_count];

        for (p, ctrl) in schema.iter().enumerate() {
            match ctrl.kind {
                ControlKind::Range => {
                    range_indices.push(p);
                    if let Some(&sv) = star_values.get(p) {
                        observed_knots[p].push(sv);
                    }
                }
                ControlKind::Switch => {
                    switch_indices.push(p);
                    let decl = ctrl.declared_options.clone().unwrap_or_default();
                    let active_names = ctrl.active_options.clone().unwrap_or_else(|| decl.clone());
                    for (opt_i, opt_name) in decl.iter().enumerate() {
                        if active_names.contains(opt_name) {
                            active_switch_options[p].push(opt_i);
                        }
                    }
                    if active_switch_options[p].is_empty() && !decl.is_empty() {
                        active_switch_options[p].push(star_values[p].round().max(0.0) as usize);
                    }
                }
            }
        }

        for stem in manifest.stems_registry.iter().filter(|s| s.enabled) {
            let meta_vals =
                parse_manifest_stem_controls(manifest, &stem.controls_meta, &star_values);
            for &p in &range_indices {
                if meta_vals[p].is_finite() {
                    observed_knots[p].push(meta_vals[p]);
                }
            }
            if let Some(raw_stmc) = proj_view.chunk_slice(ProjChunkKind::Stmc, stem.chunk_id)
                && let Ok(stmc) = verify_proj_stmc_capsule(raw_stmc)
            {
                for w in &stmc.windows {
                    let p = usize::from(w.control_id);
                    if p < p_count
                        && w.ctrl_kind == 0
                        && w.window_weight.is_finite()
                        && w.window_weight > 0.0
                        && w.u_phys.is_finite()
                    {
                        observed_knots[p].push(w.u_phys);
                    }
                }
            }
        }

        for &p in &range_indices {
            let [lo, hi] = Self::safe_unconditional_range(&schema[p], star_values[p]);
            let knots = &mut observed_knots[p];
            for v in knots.iter_mut() {
                *v = v.clamp(lo, hi);
            }
            knots.sort_by(f32::total_cmp);
            knots.dedup_by(|a, b| (*a - *b).abs() <= 1.0e-4);
        }

        Self {
            schema,
            star_values,
            range_indices,
            switch_indices,
            observed_knots,
            active_switch_options,
        }
    }

    fn safe_unconditional_range(ctrl: &ControlSchemaDef, star: f32) -> [f32; 2] {
        ctrl.safe_clamped_range
            .or(ctrl.declared_range)
            .unwrap_or([star, star])
    }

    /// Returns the audited safe `[min, max]` interval for range control `ctrl_idx` intersected
    /// with all matching `[CLAMP-CORNER]` `conditional_bounds` at `full_controls`.
    #[must_use]
    pub(crate) fn safe_range_at(&self, ctrl_idx: usize, full_controls: &[f32]) -> (f32, f32) {
        let ctrl = &self.schema[ctrl_idx];
        let star = self.star_values[ctrl_idx];
        let [mut lo, mut hi] = ctrl
            .safe_clamped_range
            .or(ctrl.declared_range)
            .unwrap_or([star, star]);
        for rule in &ctrl.conditional_bounds {
            let matches_all = rule.when.iter().all(|(sw_id, opt_name)| {
                let Some(sw_idx) = self.schema.iter().position(|c| &c.id == sw_id) else {
                    return false;
                };
                let cur_opt = full_controls
                    .get(sw_idx)
                    .copied()
                    .unwrap_or(0.0)
                    .round()
                    .max(0.0) as usize;
                self.schema[sw_idx]
                    .declared_options
                    .as_ref()
                    .and_then(|opts| opts.get(cur_opt))
                    .is_some_and(|cur_name| cur_name == opt_name)
            });
            if matches_all {
                if let Some(r_lo) = rule.min {
                    lo = lo.max(r_lo as f32);
                }
                if let Some(r_hi) = rule.max {
                    hi = hi.min(r_hi as f32);
                }
            }
        }
        if lo > hi {
            let c = star.clamp(hi, lo);
            (c, c)
        } else {
            (lo, hi)
        }
    }
}

fn count_departing_controls(u: &[f32], star: &[f32]) -> usize {
    u.iter()
        .zip(star)
        .filter(|&(a, b)| (*a - *b).abs() > 1.0e-4)
        .count()
}

fn pick_off_knot_between(star: f32, endpoint: f32, knots: &[f32], frac: f32) -> Option<f32> {
    if (endpoint - star).abs() <= 0.12 {
        return None;
    }
    for &alpha in &[frac, 0.43_f32, 0.68_f32, 0.31_f32] {
        let cand = star + alpha * (endpoint - star);
        let clear_of_knots = knots.iter().all(|&k| (cand - k).abs() > 0.035);
        if clear_of_knots && (cand - star).abs() > 0.05 {
            return Some(cand);
        }
    }
    None
}

/// Builds `L4` (`1` Knob Moved, `\|u - u_0\|_0 = 1`, Out-of-Sample Single-Knob) operating points
/// and a 1-D single-knob continuous `MODE_A_SWEEP` strictly within captured & audited bounds.
#[must_use]
pub(crate) fn build_l4_single_knob_cases(
    domain: &AuditedControlDomain,
    num_frames: usize,
) -> Vec<OutOfSampleControlCase> {
    let p_count = domain.schema.len();
    if p_count == 0 || num_frames == 0 {
        return Vec::new();
    }
    let mut cases = Vec::new();

    // 1. Single-knob captured corners / endpoints (representative controls up to 4 range knobs).
    for &p in domain.range_indices.iter().take(4) {
        let (lo, hi) = domain.safe_range_at(p, &domain.star_values);
        let star_p = domain.star_values[p];
        let far_corner = if (hi - star_p).abs() >= (star_p - lo).abs() {
            hi
        } else {
            lo
        };
        if (far_corner - star_p).abs() > 0.05 {
            let mut u = domain.star_values.clone();
            u[p] = far_corner;
            debug_assert_eq!(count_departing_controls(&u, &domain.star_values), 1);
            cases.push(OutOfSampleControlCase {
                label: format!("l4_1knob_corner_{}", domain.schema[p].id),
                active_control_arity: 1,
                is_continuous_sweep: false,
                flips_switch: false,
                control_values: u,
                control_trajectories: None,
            });
        }
    }

    // 2. Single-switch observed option flips with all range knobs held at ReferencePivot.
    for &sw_idx in &domain.switch_indices {
        let star_opt = domain.star_values[sw_idx].round().max(0.0) as usize;
        if let Some(&alt_opt) = domain.active_switch_options[sw_idx]
            .iter()
            .find(|&&o| o != star_opt)
        {
            let mut u = domain.star_values.clone();
            u[sw_idx] = alt_opt as f32;
            // Verify every range control's ReferencePivot value lies inside conditional_bounds at alt_opt.
            let star_valid_at_switch = domain.range_indices.iter().all(|&rp| {
                let (lo, hi) = domain.safe_range_at(rp, &u);
                u[rp] >= lo - 1.0e-4 && u[rp] <= hi + 1.0e-4
            });
            if star_valid_at_switch {
                cases.push(OutOfSampleControlCase {
                    label: format!("l4_1switch_{}_opt_{alt_opt}", domain.schema[sw_idx].id),
                    active_control_arity: 1,
                    is_continuous_sweep: false,
                    flips_switch: true,
                    control_values: u,
                    control_trajectories: None,
                });
            }
        }
    }

    // 3. Single-knob unseen interior off-knot points (u_p strictly between ReferencePivot and corner).
    for &p in domain.range_indices.iter().take(4) {
        let (lo, hi) = domain.safe_range_at(p, &domain.star_values);
        let star_p = domain.star_values[p];
        for (tag, endpoint) in [("hi", hi), ("lo", lo)] {
            if let Some(interior) =
                pick_off_knot_between(star_p, endpoint, &domain.observed_knots[p], 0.57)
            {
                let mut u = domain.star_values.clone();
                u[p] = interior.clamp(lo, hi);
                cases.push(OutOfSampleControlCase {
                    label: format!("l4_1knob_interior_{}_{tag}", domain.schema[p].id),
                    active_control_arity: 1,
                    is_continuous_sweep: false,
                    flips_switch: false,
                    control_values: u,
                    control_trajectories: None,
                });
                break;
            }
        }
    }

    // 4. 1-D single-knob continuous MODE_A_SWEEP on the widest captured range control.
    let widest_range = domain
        .range_indices
        .iter()
        .copied()
        .map(|p| {
            let (lo, hi) = domain.safe_range_at(p, &domain.star_values);
            (p, lo, hi, hi - lo)
        })
        .filter(|&(_, _, _, span)| span > 0.10)
        .max_by(|a, b| a.3.total_cmp(&b.3));
    if let Some((p_sweep, lo, hi, span)) = widest_range {
        let sr = 48_000.0_f64;
        let duration_s = (num_frames as f64 / sr).max(0.20);
        let freq_hz = (1.35 / duration_s).clamp(0.90, 4.25);
        let mid = 0.5 * f64::from(lo + hi);
        let amp = 0.44 * f64::from(span);
        let mut trajs: Vec<Vec<f32>> = domain
            .star_values
            .iter()
            .map(|&sv| vec![sv; num_frames])
            .collect();
        trajs[p_sweep] = (0..num_frames)
            .map(|i| {
                let t = (i as f64) / sr;
                ((mid + amp * (TAU * freq_hz * t + 0.35).sin()) as f32).clamp(lo, hi)
            })
            .collect();
        let initial_controls: Vec<f32> = trajs.iter().map(|tr| tr[0]).collect();
        cases.push(OutOfSampleControlCase {
            label: format!("l4_1knob_mode_a_sweep_{}", domain.schema[p_sweep].id),
            active_control_arity: 1,
            is_continuous_sweep: true,
            flips_switch: false,
            control_values: initial_controls,
            control_trajectories: Some(trajs),
        });
    }

    cases
}

/// Builds `L6` (`>= 2` Knobs Moved, `\|u - u_0\|_0 >= 2`, Out-of-Sample Multi-Knob) operating
/// points and a simultaneous multi-knob Lissajous `MODE_A_SWEEP`, keeping every individual control
/// strictly within its captured bounds and audited `[CLAMP-CORNER]` `conditional_bounds`.
#[must_use]
pub(crate) fn build_l6_multi_knob_cases(
    domain: &AuditedControlDomain,
    num_frames: usize,
) -> Vec<OutOfSampleControlCase> {
    if domain.schema.len() < 2 || num_frames == 0 {
        return Vec::new();
    }
    let mut cases = Vec::new();
    let active_ranges: Vec<(usize, f32, f32)> = domain
        .range_indices
        .iter()
        .copied()
        .filter_map(|p| {
            let (lo, hi) = domain.safe_range_at(p, &domain.star_values);
            ((hi - lo) > 0.10).then_some((p, lo, hi))
        })
        .collect();

    // 1. Multi-knob corners & simultaneous interior points across >= 2 continuous range controls.
    if active_ranges.len() >= 2 {
        for (name, even_hi, odd_hi, scale) in [
            ("l6_multiknob_corner_same", true, true, 0.96_f32),
            ("l6_multiknob_corner_opposed", true, false, 0.96_f32),
            ("l6_multiknob_interior_mixed", true, false, 0.57_f32),
            ("l6_multiknob_interior_paired", false, false, 0.61_f32),
        ] {
            let mut u = domain.star_values.clone();
            for (k, &(p, lo, hi)) in active_ranges.iter().enumerate() {
                let star_p = domain.star_values[p];
                let use_hi = if k % 2 == 0 { even_hi } else { odd_hi };
                let target_end = if use_hi && (hi - star_p).abs() > 0.05 {
                    hi
                } else if (star_p - lo).abs() > 0.05 {
                    lo
                } else {
                    hi
                };
                u[p] = (star_p + scale * (target_end - star_p)).clamp(lo, hi);
            }
            let arity = count_departing_controls(&u, &domain.star_values);
            if arity >= 2 {
                cases.push(OutOfSampleControlCase {
                    label: name.to_string(),
                    active_control_arity: arity,
                    is_continuous_sweep: false,
                    flips_switch: false,
                    control_values: u,
                    control_trajectories: None,
                });
            }
        }

        // 2. Simultaneous multi-knob Lissajous MODE_A_SWEEP strictly inside captured bounds.
        let sr = 48_000.0_f64;
        let duration_s = (num_frames as f64 / sr).max(0.20);
        let mut trajs: Vec<Vec<f32>> = domain
            .star_values
            .iter()
            .map(|&sv| vec![sv; num_frames])
            .collect();
        for (k, &(p, lo, hi)) in active_ranges.iter().enumerate() {
            let cycles = 1.25 + 0.43 * ((k % 5) as f64);
            let freq_hz = (cycles / duration_s).clamp(0.85, 4.50);
            let phase = 0.40 + 1.17 * (k as f64);
            let mid = 0.5 * f64::from(lo + hi);
            let amp = 0.44 * f64::from(hi - lo);
            trajs[p] = (0..num_frames)
                .map(|i| {
                    let t = (i as f64) / sr;
                    ((mid + amp * (TAU * freq_hz * t + phase).sin()) as f32).clamp(lo, hi)
                })
                .collect();
        }
        let initial_controls: Vec<f32> = trajs.iter().map(|tr| tr[0]).collect();
        cases.push(OutOfSampleControlCase {
            label: "l6_multiknob_mode_a_sweep_lissajous".to_string(),
            active_control_arity: active_ranges.len(),
            is_continuous_sweep: true,
            flips_switch: false,
            control_values: initial_controls,
            control_trajectories: Some(trajs),
        });
    }

    // 3. Audited switch + range combinations strictly respecting [CLAMP-CORNER] conditional_bounds.
    for &sw_idx in &domain.switch_indices {
        let star_opt = domain.star_values[sw_idx].round().max(0.0) as usize;
        let Some(&alt_opt) = domain.active_switch_options[sw_idx]
            .iter()
            .find(|&&o| o != star_opt)
        else {
            continue;
        };
        let mut u = domain.star_values.clone();
        u[sw_idx] = alt_opt as f32;
        for &rp in &domain.range_indices {
            let (lo, hi) = domain.safe_range_at(rp, &u);
            let star_rp = domain.star_values[rp].clamp(lo, hi);
            let far = if (hi - star_rp).abs() >= (star_rp - lo).abs() {
                hi
            } else {
                lo
            };
            if (far - star_rp).abs() > 0.06 {
                u[rp] = (star_rp + 0.62 * (far - star_rp)).clamp(lo, hi);
            } else {
                u[rp] = star_rp;
            }
        }
        let arity = count_departing_controls(&u, &domain.star_values);
        if arity >= 2 {
            cases.push(OutOfSampleControlCase {
                label: format!(
                    "l6_audited_switch_{}_opt_{alt_opt}",
                    domain.schema[sw_idx].id
                ),
                active_control_arity: arity,
                is_continuous_sweep: false,
                flips_switch: true,
                control_values: u,
                control_trajectories: None,
            });
        }
    }

    cases
}

fn build_broadband_ltas_burst(num_frames: usize, phase_skew: f64, target_peak: f64) -> Vec<f32> {
    if num_frames == 0 {
        return Vec::new();
    }
    let centers = canonical_ltas_33_centers_hz();
    let sr = 48_000.0_f64;
    let mut out = Vec::with_capacity(num_frames);
    let mut peak = 0.0_f64;
    let raw: Vec<f64> = (0..num_frames)
        .map(|i| {
            let t = (i as f64) / sr;
            let burst_pos = (i % 6_144) as f64 / 6_144.0;
            let env = 0.25 + 0.75 * (-3.2 * burst_pos).exp();
            let swell = 0.75 + 0.25 * (TAU * 0.9 * t + phase_skew).sin();
            let mut sum = 0.0_f64;
            for (k, &fc) in centers.iter().enumerate() {
                if fc >= 0.45 * sr {
                    continue;
                }
                let ph = ((k + 1) as f64) * core::f64::consts::GOLDEN_RATIO + phase_skew;
                sum += (TAU * fc * t + ph).sin();
            }
            let sample = (sum / 18.0) * env * swell;
            peak = peak.max(sample.abs());
            sample
        })
        .collect();
    let scale = if peak > 1.0e-9 {
        target_peak / peak
    } else {
        1.0
    };
    for s in raw {
        out.push((s * scale) as f32);
    }
    out
}

fn build_quiet_probe_24_to_36_dbfs(num_frames: usize, phase_skew: f64) -> Vec<f32> {
    if num_frames == 0 {
        return Vec::new();
    }
    let centers = canonical_ltas_33_centers_hz();
    let sr = 48_000.0_f64;
    let active_bands: Vec<f64> = centers.into_iter().filter(|&fc| fc < 0.45 * sr).collect();
    let unit_rms_norm = (0.5 * (active_bands.len().max(1) as f64)).sqrt();
    let denom = (num_frames.saturating_sub(1)).max(1) as f64;
    (0..num_frames)
        .map(|i| {
            let t = (i as f64) / sr;
            let frac = (i as f64) / denom;
            let arch = 0.5 * (1.0 + (TAU * frac).cos());
            let target_rms = QUIET_PROBE_RMS_LO_36DBFS
                * (QUIET_PROBE_RMS_HI_24DBFS / QUIET_PROBE_RMS_LO_36DBFS).powf(arch);
            let mut sum = 0.0_f64;
            for (k, &fc) in active_bands.iter().enumerate() {
                let ph = ((k + 1) as f64) * core::f64::consts::GOLDEN_RATIO + phase_skew;
                sum += (TAU * fc * t + ph).sin();
            }
            ((sum / unit_rms_norm) * target_rms) as f32
        })
        .collect()
}

/// Returns the `[start..end)` frame slice inside [`build_unseen_holdout_excitation_48k`] carrying
/// the dedicated `-24..-36 dBFS` quiet probe segment.
#[must_use]
pub(crate) const fn quiet_probe_frame_range(num_frames: usize) -> Range<usize> {
    let a5_len = (num_frames * 2) / 5;
    let nom_len = (num_frames * 7) / 20;
    (a5_len + nom_len)..num_frames
}

fn smooth_segment_seams(buf: &mut [f32], seam_indices: &[usize]) {
    let half_fade = 64_usize;
    let n = buf.len();
    for &seam in seam_indices {
        if seam <= half_fade || seam + half_fade >= n {
            continue;
        }
        for k in 0..half_fade {
            let w = 0.5
                * (1.0 - (core::f64::consts::PI * (k as f64) / (half_fade as f64)).cos()) as f32;
            buf[seam - half_fade + k] *= 1.0 - w;
            buf[seam + k] *= w;
        }
    }
}

/// Builds a deterministic unseen `48 kHz` full-bandwidth holdout stimulus distinct from
/// `Schoukens–Pintelon` training coresets, combining an unseen `A5` musical phrase (`40%`),
/// a nominal `33`-band broadband burst/swell stream (`35%`), and a `-24..-36 dBFS` quiet probe
/// (`25%`) to excite all `8-Domain UATT` metrics and input-level zones (`Zone 0..3`).
#[must_use]
pub(crate) fn build_unseen_holdout_excitation_48k(
    seed_tag: u64,
    topology: TopologyProbeMode,
    num_frames: usize,
) -> (Vec<f32>, Option<Vec<f32>>) {
    let stereo_in = matches!(
        topology,
        TopologyProbeMode::TrueStereo2To2 | TopologyProbeMode::DualInToMono2To1
    );
    let ch_count = if stereo_in { 2 } else { 1 };
    let a5_len = (num_frames * 2) / 5;
    let nom_len = (num_frames * 7) / 20;
    let quiet_len = num_frames.saturating_sub(a5_len + nom_len);
    let seams = [a5_len, a5_len + nom_len];

    let seed = deterministic_seed_256(seed_tag);
    let (a5_l, a5_r) = synthesize_a5_musical_transient_coreset(&seed, a5_len, ch_count, 48_000);
    let bb_l = build_broadband_ltas_burst(nom_len, 0.0, 0.48);
    let quiet_l = build_quiet_probe_24_to_36_dbfs(quiet_len, 0.37);

    let mut dry_l = Vec::with_capacity(num_frames);
    dry_l.extend_from_slice(&a5_l);
    dry_l.extend_from_slice(&bb_l);
    dry_l.extend_from_slice(&quiet_l);
    dry_l.truncate(num_frames);
    smooth_segment_seams(&mut dry_l, &seams);

    let dry_r = if stereo_in {
        let bb_r = build_broadband_ltas_burst(nom_len, 0.93, 0.46);
        let quiet_r = build_quiet_probe_24_to_36_dbfs(quiet_len, 1.29);
        let mut r = Vec::with_capacity(num_frames);
        r.extend_from_slice(a5_r.as_deref().unwrap_or(&a5_l));
        r.extend_from_slice(&bb_r);
        r.extend_from_slice(&quiet_r);
        r.truncate(num_frames);
        smooth_segment_seams(&mut r, &seams);
        Some(r)
    } else {
        None
    };

    (dry_l, dry_r)
}
