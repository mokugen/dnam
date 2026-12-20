#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! Active Alignment Probe Cascade, Max-Observability Reference Pivot Selection (`w*`), and
//! `400 ms` Manual Studio Active-Signal Pre-Check (`stimulus::pipeline::fullband::active_align`).
//!
//! Canonical References:
//! - `docs/specs/training/capture_and_alignment.md`
//!   (`ref[train.capture.planner.schedule]`, `ref[train.capture.alignment.multi-regime]`)

use std::collections::BTreeMap;

use crate::stimulus::fft::rfft_bins;
use dnam_engine::schema::{ControlKind, DnamError};

use crate::align::estimate_hybrid_multiregime_alignment;
use crate::proj::schema::DnamProjManifest;
use crate::stimulus::batch::{
    build_controls_meta_map, control_declared_bounds, default_control_vector,
};
use crate::stimulus::laws::TopologyProbeMode;
use crate::stimulus::pipeline::stems::render_endpoint_probe_48k;
use crate::targets::DistillationTarget;

use super::causal_guard::has_causal_probe_activity;

/// Minimum wet RMS (`-60 dBFS`) required for an active alignment probe candidate.
pub(crate) const ACTIVE_ALIGN_MIN_RMS_LIN: f64 = 1.0e-3;
/// Strong broadband wet RMS (`-46 dBFS`) permitting immediate single-probe lock on the declared default.
const ACTIVE_ALIGN_STRONG_RMS_LIN: f64 = 5.0e-3;
/// Minimum broadband linear coherence required for active alignment candidate acceptance.
pub(crate) const ACTIVE_ALIGN_MIN_COHERENCE: f64 = 0.20;
/// Canonical `400 ms` manual Studio active-signal pre-check window at `48 kHz`.
pub(crate) const STUDIO_PRECHECK_SAMPLES_48K: usize = 19_200;

/// Result of the Active Alignment Probe Cascade selecting the max-observability Reference Pivot
/// `w*` and active probe return immune to muted `-inf dBFS` defaults (`ADR-0030`, `REQ-1.6`).
#[derive(Debug, Clone)]
pub(in crate::stimulus::pipeline) struct ActivePivotProbeResult {
    /// Physical control vector for the selected Reference Pivot `w*`.
    pub pivot_ctrls: Vec<f32>,
    /// `controls_meta` JSON map for `w*`.
    pub pivot_meta: BTreeMap<String, serde_json::Value>,
    /// Rendered active-pivot left-channel comb probe response (`48 kHz`).
    pub probe_wet_l: Vec<f32>,
    /// Rendered active-pivot optional right-channel comb probe response (`48 kHz`).
    pub probe_wet_r: Option<Vec<f32>>,
    /// `true` iff the selected candidate cleared the `-60 dBFS` + `coherence >= 0.20` gate.
    #[cfg_attr(not(test), allow(dead_code))]
    pub locked_active: bool,
    /// Maximum normalized infinity-norm distance `||u_0 - u_pivot||_inf` across continuous Range
    /// controls (`>= 1.0` when any switch departs from default).
    #[cfg_attr(not(test), allow(dead_code))]
    pub default_departure_inf: f32,
}

/// Summary of a `400 ms` Studio manual physical-pot active-signal pre-check.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StudioPrecheckReport {
    /// `true` iff wet energy clears `-60 dBFS` with finite non-degenerate AC signal.
    pub is_active: bool,
    /// Measured wet RMS level in dBFS (`-120.0` when silent).
    pub wet_rms_dbfs: f32,
    /// Normalized RMS envelope modulation variance across `50 ms` sub-blocks (`>= 0.0`).
    pub modulation_variance: f32,
}

fn signal_rms(l: &[f32], r: Option<&[f32]>) -> f64 {
    if l.is_empty() {
        return 0.0;
    }
    let mut e = 0.0_f64;
    let mut cnt = 0_usize;
    for &v in l {
        if v.is_finite() {
            let vf = f64::from(v);
            e += vf * vf;
            cnt += 1;
        }
    }
    if let Some(rr) = r {
        for &v in rr {
            if v.is_finite() {
                let vf = f64::from(v);
                e += vf * vf;
                cnt += 1;
            }
        }
    }
    if cnt == 0 {
        0.0
    } else {
        (e / (cnt as f64)).sqrt()
    }
}

/// Computes normalized broadband spectral coverage (`0..=1`) and harmonic/non-carrier distortion
/// proxy (`>= 0`) over a `4,096`-sample FFT window for Reference Pivot observability ranking.
fn broadband_erb_and_thd_proxy(wet_l: &[f32]) -> (f64, f64) {
    const N_FFT: usize = 4_096;
    if wet_l.len() < N_FFT {
        return (0.5, 0.0);
    }
    let start = wet_l.len().saturating_sub(N_FFT);
    let windowed: Vec<f32> = (0..N_FFT)
        .map(|i| {
            let w = 0.5 - 0.5 * (std::f64::consts::TAU * (i as f64) / (N_FFT as f64)).cos();
            let v = wet_l[start + i];
            if v.is_finite() {
                (f64::from(v) * w) as f32
            } else {
                0.0
            }
        })
        .collect();
    let spec = rfft_bins(&windowed);
    let band_edges = [4_usize, 10, 22, 46, 96, 200, 420, 860, 1_700];
    let mut band_e = [0.0_f64; 8];
    let mut total_e = 0.0_f64;
    let mut peak_e = 0.0_f64;
    for b in 0..8 {
        let mut e = 0.0_f64;
        for bin in band_edges[b]..band_edges[b + 1].min(spec.len()) {
            let p = spec[bin].norm_sqr();
            e += p;
        }
        band_e[b] = e;
        total_e += e;
        peak_e = peak_e.max(e);
    }
    if total_e <= 1.0e-18 || peak_e <= 1.0e-18 {
        return (0.0, 0.0);
    }
    let active_bands = band_e.iter().filter(|&&e| e >= 1.0e-3 * peak_e).count() as f64;
    let broadband_erb = (active_bands / 8.0).clamp(0.125, 1.0);
    let hf_ratio = ((band_e[5] + band_e[6] + band_e[7]) / total_e).clamp(0.0, 1.0);
    (broadband_erb, hf_ratio)
}

fn eval_probe_observability(
    dry_l: &[f32],
    wet_l: &[f32],
    wet_r: Option<&[f32]>,
) -> (bool, f64, f64) {
    let rms = signal_rms(wet_l, wet_r);
    if rms < ACTIVE_ALIGN_MIN_RMS_LIN {
        return (false, 0.0, rms);
    }
    let n = dry_l.len().min(wet_l.len()).min(16_384);
    let coh = if n >= 512 {
        estimate_hybrid_multiregime_alignment(&dry_l[..n], &wet_l[..n], 48_000, 1_024, None, false)
            .map_or(0.0, |e| e.linear_coherence.abs())
    } else {
        0.0
    };
    let causal_ok = has_causal_probe_activity(dry_l, wet_l)
        || wet_r.is_some_and(|r| has_causal_probe_activity(dry_l, r));
    let active = coh >= ACTIVE_ALIGN_MIN_COHERENCE || causal_ok;
    let (erb, thd_proxy) = broadband_erb_and_thd_proxy(wet_l);
    let score = rms * erb * (1.0 + thd_proxy);
    (active, score, rms)
}

fn norm_to_phys(
    manifest: &DnamProjManifest,
    u_norm: f32,
    sw_shift: usize,
) -> (Vec<f32>, BTreeMap<usize, String>) {
    let base = default_control_vector(manifest);
    let mut vals = Vec::with_capacity(manifest.base.controls_schema.len());
    let mut sw_map = BTreeMap::new();
    for (idx, ctrl) in manifest.base.controls_schema.iter().enumerate() {
        match ctrl.kind {
            ControlKind::Range => {
                let (lo, hi) = control_declared_bounds(ctrl);
                let alpha = 0.5 * (u_norm.clamp(-1.0, 1.0) + 1.0);
                vals.push(lo + (hi - lo) * alpha);
            }
            ControlKind::Switch => {
                let opts = ctrl.declared_options.as_deref().unwrap_or(&[]);
                let n_opts = opts.len().max(1);
                let def_opt =
                    (base.get(idx).copied().unwrap_or(0.0).round() as usize).min(n_opts - 1);
                let opt = (def_opt + sw_shift) % n_opts;
                vals.push(opt as f32);
                if let Some(name) = opts.get(opt) {
                    sw_map.insert(idx, name.clone());
                }
            }
        }
    }
    (vals, sw_map)
}

/// Computes `||u_0 - u_pivot||_inf` across continuous controls (returns `>= 1.0` if any switch
/// option differs from default).
#[must_use]
pub(crate) fn compute_default_departure_inf(
    manifest: &DnamProjManifest,
    default_ctrls: &[f32],
    pivot_ctrls: &[f32],
) -> f32 {
    let mut max_dep = 0.0_f32;
    for (idx, ctrl) in manifest.base.controls_schema.iter().enumerate() {
        let d = default_ctrls.get(idx).copied().unwrap_or(0.0);
        let p = pivot_ctrls.get(idx).copied().unwrap_or(d);
        match ctrl.kind {
            ControlKind::Range => {
                let (lo, hi) = control_declared_bounds(ctrl);
                let half_span = (0.5 * (hi - lo)).max(1.0e-6);
                let dep = (d - p).abs() / half_span;
                max_dep = max_dep.max(dep);
            }
            ControlKind::Switch => {
                if (d - p).abs() > 0.25 {
                    max_dep = max_dep.max(1.0);
                }
            }
        }
    }
    max_dep
}

/// Runs the deterministic Active Alignment Probe Cascade to locate an active, high-observability
/// Reference Pivot `w*` (`RMS >= -60 dBFS`, `coherence >= 0.20`) completely immune to muted
/// `-inf dBFS` or dry-bypassed defaults (`ref[train.capture.alignment.multi-regime]`).
pub(in crate::stimulus::pipeline) fn run_active_alignment_probe_cascade(
    target: &mut dyn DistillationTarget,
    manifest: &DnamProjManifest,
    sample_rate_hz: u32,
    topology_mode: TopologyProbeMode,
    probe_dry_l_48k: &[f32],
) -> Result<ActivePivotProbeResult, DnamError> {
    let default_ctrls = default_control_vector(manifest);
    let empty_sw = BTreeMap::new();
    if manifest.base.controls_schema.is_empty() {
        let (wl, wr) = render_endpoint_probe_48k(
            target,
            probe_dry_l_48k,
            sample_rate_hz,
            topology_mode,
            &default_ctrls,
        )?;
        let (active, _, _) = eval_probe_observability(probe_dry_l_48k, &wl, wr.as_deref());
        let meta = build_controls_meta_map(manifest, &default_ctrls, &empty_sw);
        return Ok(ActivePivotProbeResult {
            pivot_ctrls: default_ctrls,
            pivot_meta: meta,
            probe_wet_l: wl,
            probe_wet_r: wr,
            locked_active: active,
            default_departure_inf: 0.0,
        });
    }

    // Build deterministic cascade: if declared default is already strictly near interior midpoint
    // (`max |u_0| <= 0.15`), probe it first; otherwise start at interior midpoint `u = 0.0` so
    // muted/boundary defaults (`Master = 0%`, `Mix = 0%`, `LfoDepth = 0%`) open immediately.
    let (mid_ctrls, mid_sw) = norm_to_phys(manifest, 0.0, 0);
    let def_dep_from_mid = compute_default_departure_inf(manifest, &default_ctrls, &mid_ctrls);
    let mut candidates: Vec<(Vec<f32>, BTreeMap<usize, String>)> = Vec::with_capacity(5);
    if def_dep_from_mid <= 0.15 {
        candidates.push((default_ctrls.clone(), BTreeMap::new()));
    } else {
        candidates.push((mid_ctrls, mid_sw));
    }
    candidates.push(norm_to_phys(manifest, 0.50, 0));
    let has_switch = manifest
        .base
        .controls_schema
        .iter()
        .any(|c| c.kind == ControlKind::Switch);
    candidates.push(norm_to_phys(manifest, 0.80, usize::from(has_switch)));
    candidates.push(norm_to_phys(manifest, -0.50, 0));
    if def_dep_from_mid > 0.15 {
        candidates.push((default_ctrls.clone(), BTreeMap::new()));
    }

    struct ScoredCandidate {
        ctrls: Vec<f32>,
        sw_map: BTreeMap<usize, String>,
        wl: Vec<f32>,
        wr: Option<Vec<f32>>,
        active: bool,
        score: f64,
        rms: f64,
    }
    let mut best: Option<ScoredCandidate> = None;
    for (idx, (ctrls, sw_map)) in candidates.into_iter().enumerate() {
        let (wl, wr) = render_endpoint_probe_48k(
            target,
            probe_dry_l_48k,
            sample_rate_hz,
            topology_mode,
            &ctrls,
        )?;
        let (active, score, rms) = eval_probe_observability(probe_dry_l_48k, &wl, wr.as_deref());
        // Fast single-probe lock on the declared default probe when clearly active above `-46 dBFS`.
        if idx == 0 && active && rms >= ACTIVE_ALIGN_STRONG_RMS_LIN {
            let meta = build_controls_meta_map(manifest, &ctrls, &sw_map);
            let dep = compute_default_departure_inf(manifest, &default_ctrls, &ctrls);
            return Ok(ActivePivotProbeResult {
                pivot_ctrls: ctrls,
                pivot_meta: meta,
                probe_wet_l: wl,
                probe_wet_r: wr,
                locked_active: true,
                default_departure_inf: dep,
            });
        }
        let replace = match &best {
            None => true,
            Some(b) => {
                (active && !b.active)
                    || (active == b.active
                        && (score > b.score + 1.0e-12 || (score == b.score && rms > b.rms)))
            }
        };
        if replace {
            best = Some(ScoredCandidate {
                ctrls,
                sw_map,
                wl,
                wr,
                active,
                score,
                rms,
            });
        }
    }

    let chosen = best.expect("non-empty candidate list");
    let meta = build_controls_meta_map(manifest, &chosen.ctrls, &chosen.sw_map);
    let dep = compute_default_departure_inf(manifest, &default_ctrls, &chosen.ctrls);
    Ok(ActivePivotProbeResult {
        pivot_ctrls: chosen.ctrls,
        pivot_meta: meta,
        probe_wet_l: chosen.wl,
        probe_wet_r: chosen.wr,
        locked_active: chosen.active,
        default_departure_inf: dep,
    })
}

/// Executes the `400 ms` (`19,200`-sample at `48 kHz`) manual Studio physical-pot active-signal
/// pre-check verifying wet energy and temporal modulation variance before committing a stratum
/// (`ref[train.capture.planner.schedule]`).
#[must_use]
pub fn evaluate_studio_active_signal_precheck_400ms(
    wet_l_48k: &[f32],
    wet_r_48k: Option<&[f32]>,
) -> StudioPrecheckReport {
    let n = wet_l_48k.len().min(STUDIO_PRECHECK_SAMPLES_48K);
    if n == 0 {
        return StudioPrecheckReport {
            is_active: false,
            wet_rms_dbfs: -120.0,
            modulation_variance: 0.0,
        };
    }
    let slice_l = &wet_l_48k[..n];
    let slice_r = wet_r_48k.map(|r| &r[..n.min(r.len())]);
    let rms = signal_rms(slice_l, slice_r);
    let rms_dbfs = if rms > 1.0e-6 {
        (20.0 * rms.log10()) as f32
    } else {
        -120.0
    };
    let blk = (n / 8).max(1);
    let mut blk_rms = Vec::with_capacity(8);
    let mut off = 0_usize;
    while off + blk <= n {
        blk_rms.push(signal_rms(&slice_l[off..off + blk], None));
        off += blk;
    }
    let mean_b = blk_rms.iter().sum::<f64>() / (blk_rms.len().max(1) as f64);
    let var_b = if mean_b > 1.0e-9 {
        blk_rms
            .iter()
            .map(|&v| ((v - mean_b) / mean_b).powi(2))
            .sum::<f64>()
            / (blk_rms.len().max(1) as f64)
    } else {
        0.0
    };
    StudioPrecheckReport {
        is_active: rms >= ACTIVE_ALIGN_MIN_RMS_LIN,
        wet_rms_dbfs: rms_dbfs,
        modulation_variance: var_b as f32,
    }
}

#[cfg(test)]
mod tests {
    use dnam_engine::schema::{ControlSchemaDef, ControlUiHints};

    use super::*;
    use crate::align::realign_fractional_kaiser64;
    use crate::targets::{StemResponse, StemStimulus};

    fn mk_range(id: &str, def: f32) -> ControlSchemaDef {
        ControlSchemaDef {
            id: id.to_string(),
            name: id.to_string(),
            kind: ControlKind::Range,
            unit: None,
            lobatto_degree: Some(2),
            anchor_nodes_norm: None,
            declared_range: Some([0.0, 1.0]),
            safe_clamped_range: Some([0.0, 1.0]),
            default: serde_json::json!(def),
            conditional_bounds: Vec::new(),
            represented_switch_options: None,
            declared_options: None,
            active_options: None,
            clamp_warning: None,
            calibration: None,
            ui_hints: ControlUiHints::default(),
            user_metadata: BTreeMap::new(),
        }
    }

    fn mk_switch(id: &str, opts: &[&str], def_idx: usize) -> ControlSchemaDef {
        ControlSchemaDef {
            id: id.to_string(),
            name: id.to_string(),
            kind: ControlKind::Switch,
            unit: None,
            lobatto_degree: None,
            anchor_nodes_norm: None,
            declared_range: None,
            safe_clamped_range: None,
            default: serde_json::json!(def_idx),
            conditional_bounds: Vec::new(),
            represented_switch_options: None,
            declared_options: Some(opts.iter().map(|s| (*s).to_string()).collect()),
            active_options: Some(opts.iter().map(|s| (*s).to_string()).collect()),
            clamp_warning: None,
            calibration: None,
            ui_hints: ControlUiHints::default(),
            user_metadata: BTreeMap::new(),
        }
    }

    struct MutedDefaultTarget {
        mode: u8, // 0 = dead default (c0==0 muted), 1 = bypass switch (sw==0 muted), 2 = inverted gate (c0>=0.4 muted)
        lag: f64,
        invert: bool,
    }

    impl DistillationTarget for MutedDefaultTarget {
        fn reset_state(&mut self) {}
        fn render_stem(&mut self, stim: &StemStimulus) -> Result<StemResponse, DnamError> {
            let c0 = stim.control_values.first().copied().unwrap_or(0.0);
            let sw = stim.control_values.get(1).copied().unwrap_or(0.0).round() as usize;
            let gain = match self.mode {
                0 => f64::from(c0), // c0 = 0.0 -> -inf dBFS silence!
                1 => {
                    if sw == 1 {
                        0.8 * f64::from(c0)
                    } else {
                        0.0
                    }
                }
                _ => {
                    if c0 < 0.35 {
                        0.7
                    } else {
                        0.0
                    }
                }
            };
            let wet_raw: Vec<f32> = stim
                .in_1
                .iter()
                .map(|&x| (gain * f64::from(x)) as f32)
                .collect();
            let out_1 = realign_fractional_kaiser64(&wet_raw, -self.lag, 0.0, self.invert);
            Ok(StemResponse {
                stem_id: stim.stem_id.clone(),
                sample_rate_hz: stim.sample_rate_hz,
                out_1,
                out_2: None,
                out_3: None,
                out_4: None,
                internal_nodes: BTreeMap::new(),
            })
        }
    }

    fn probe_wave() -> Vec<f32> {
        let mut x = vec![0.0_f32; 12_000];
        for (i, slot) in x.iter_mut().enumerate().skip(1_024) {
            let t = (i as f64) / 48_000.0;
            *slot = (0.25 * (std::f64::consts::TAU * 220.0 * t).sin()
                + 0.18 * (std::f64::consts::TAU * 1_180.0 * t).cos()
                + 0.14 * (std::f64::consts::TAU * 3_420.0 * t).sin()) as f32;
        }
        x
    }

    #[test]
    fn test_active_alignment_cascade_wakes_muted_default_bypass_switch_and_inverted_gate() {
        let dry = probe_wave();

        // 1. Dead default (`Master = 0%`, `-inf dBFS`, 24.35-sample lag, -1 polarity)
        let mut m0 = DnamProjManifest::default_reference();
        m0.base.controls_schema = vec![mk_range("master", 0.0)];
        let mut t0 = MutedDefaultTarget {
            mode: 0,
            lag: 24.35,
            invert: true,
        };
        let res0 = run_active_alignment_probe_cascade(
            &mut t0,
            &m0,
            48_000,
            TopologyProbeMode::Mono1To1,
            &dry,
        )
        .unwrap();
        assert!(res0.locked_active);
        assert!((res0.pivot_ctrls[0] - 0.5).abs() < 1.0e-5);
        assert!(res0.default_departure_inf > 0.75);
        let est = estimate_hybrid_multiregime_alignment(
            &dry,
            &res0.probe_wet_l,
            48_000,
            128,
            None,
            false,
        )
        .unwrap();
        assert!((est.total_lag_samples - 24.35).abs() < 0.15);
        assert!(est.polarity_inverted);

        // 2. Bypass switch default (`sw = 0` silent -> wakes on toggled-switch midpoint probe `sw = 1`)
        let mut m1 = DnamProjManifest::default_reference();
        m1.base.controls_schema =
            vec![mk_range("lvl", 0.0), mk_switch("bypass", &["Off", "On"], 0)];
        let mut t1 = MutedDefaultTarget {
            mode: 1,
            lag: 8.0,
            invert: false,
        };
        let res1 = run_active_alignment_probe_cascade(
            &mut t1,
            &m1,
            48_000,
            TopologyProbeMode::Mono1To1,
            &dry,
        )
        .unwrap();
        assert!(res1.locked_active);
        assert_eq!(res1.pivot_ctrls[1], 1.0);

        // 3. Inverted gate (`c0 >= 0.35` silent -> wakes on lower-quarter interior probe `u_norm = -0.5` -> `0.25`)
        let mut m2 = DnamProjManifest::default_reference();
        m2.base.controls_schema = vec![mk_range("gate", 1.0)];
        let mut t2 = MutedDefaultTarget {
            mode: 2,
            lag: 4.0,
            invert: false,
        };
        let res2 = run_active_alignment_probe_cascade(
            &mut t2,
            &m2,
            48_000,
            TopologyProbeMode::Mono1To1,
            &dry,
        )
        .unwrap();
        assert!(res2.locked_active);
        assert!((res2.pivot_ctrls[0] - 0.25).abs() < 1.0e-5);

        // 4. Studio 400 ms pre-check detects active vs silent buffer cleanly.
        let silent_rep = evaluate_studio_active_signal_precheck_400ms(&vec![0.0; 19_200], None);
        assert!(!silent_rep.is_active);
        let active_rep = evaluate_studio_active_signal_precheck_400ms(&dry, None);
        assert!(active_rep.is_active && active_rep.wet_rms_dbfs > -30.0);
    }
}
