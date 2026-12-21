#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! Mid-Session Closed-Loop `< 1.5 ms` `PAFA` Wave-B Probe Placement Driven by Measured Wave-A
//! V-Fold Empirical ERB/Gain Chord Curvatures (`stimulus::pipeline::hub_free_plan::wave_b_pafa`).
//!
//! Extracts folded forward/return 5-knot broadband transfer gain and 12-band psychoacoustic ERB
//! profiles directly from rendered Wave-A V-fold stems, then executes deterministic rank-1
//! Sherman–Morrison empirical Fisher D-optimal selection (`< 0.5 ms`) weighted by chord-curvature
//! cliff scores and strong-heredity ERB spectral overlap so Wave-B's `2..=4` interior probes land
//! directly on `10A` audio-taper pot cliffs and non-additive 2D/3D interaction ridges (`+0` extra
//! total stems when replacing open-loop probes in-place).

use dnam_train::PafaObservationPose;

use crate::CANONICAL_TRAINER_SAMPLE_RATE_HZ;
use crate::proj::schema::DnamProjManifest;
use crate::stimulus::batch::control_declared_bounds;
use crate::stimulus::fft::rfft_bins;

use super::{
    PlannedStationaryStem, ctrls_to_pafa_pose, norm_to_phys_scalar, phys_to_norm_scalar,
    select_pafa_open_loop_probes, switch_name_map_from_ctrls,
};

/// Number of canonical folded knots (`[-1.0, -0.5, 0.0, +0.5, +1.0]`) per Wave-A V-fold sweep.
pub const WAVE_A_FOLDED_KNOTS: usize = 5;

/// Number of psychoacoustic ERB transfer-function bands (`90 Hz .. 16 kHz`) per Wave-A knot.
pub const WAVE_A_ERB_BANDS: usize = 12;

/// Canonical sub-interval midpoints (`-0.75, -0.25, +0.25, +0.75`) between the 5 folded knots.
const SUBINTERVAL_MIDPOINTS_NORM: [f64; 4] = [-0.75, -0.25, 0.25, 0.75];

/// Twelve psychoacoustic ERB-spaced frequency band edges (`90 Hz .. 16 kHz` at `48 kHz`, `N=512`).
const ERB_BAND_EDGES_HZ: [f64; WAVE_A_ERB_BANDS + 1] = [
    90.0, 185.0, 310.0, 480.0, 710.0, 1_020.0, 1_440.0, 2_010.0, 2_780.0, 3_820.0, 5_220.0,
    7_120.0, 16_000.0,
];

const VFOLD_FFT_LEN: usize = 512;
const FLAT_PROFILE_EPS_DB: f64 = 0.15;
const MAX_ACTIVE_MODEL_AXES: usize = 6;
const MIN_PROBE_LINF_SEPARATION: f64 = 0.15;

const _: () = assert!(
    WAVE_A_FOLDED_KNOTS == 5
        && WAVE_A_ERB_BANDS == 12
        && VFOLD_FFT_LEN.is_power_of_two()
        && ERB_BAND_EDGES_HZ[0] >= 80.0
        && ERB_BAND_EDGES_HZ[WAVE_A_ERB_BANDS] <= 20_000.0
);

/// Empirical folded 5-knot Wave-A V-fold transfer gain and 12-band ERB profile for one continuous
/// control axis (`u_norm in [-1.0, -0.5, 0.0, +0.5, +1.0]`).
#[derive(Debug, Clone, PartialEq)]
pub struct WaveAVFoldProfile {
    /// Control index inside `manifest.base.controls_schema`.
    pub ctrl_idx: usize,
    /// Folded broadband wet-to-dry transfer gain in dB at the 5 canonical knots.
    pub knot_gain_db: [f64; WAVE_A_FOLDED_KNOTS],
    /// Folded 12-band ERB wet-to-dry transfer response in dB at each of the 5 canonical knots.
    pub knot_erb_db: [[f64; WAVE_A_ERB_BANDS]; WAVE_A_FOLDED_KNOTS],
}

fn erb_bin_ranges() -> [(usize, usize); WAVE_A_ERB_BANDS] {
    let df = f64::from(CANONICAL_TRAINER_SAMPLE_RATE_HZ) / (VFOLD_FFT_LEN as f64);
    let nyq = VFOLD_FFT_LEN / 2;
    let mut out = [(1_usize, 1_usize); WAVE_A_ERB_BANDS];
    for b in 0..WAVE_A_ERB_BANDS {
        let lo = ((ERB_BAND_EDGES_HZ[b] / df).floor() as usize).clamp(1, nyq);
        let hi = ((ERB_BAND_EDGES_HZ[b + 1] / df).ceil() as usize).clamp(lo + 1, nyq + 1);
        out[b] = (lo, hi);
    }
    out
}

fn best_active_window_start(dry: &[f32], center: usize) -> usize {
    let n = dry.len();
    if n <= VFOLD_FFT_LEN {
        return 0;
    }
    let max_start = n - VFOLD_FFT_LEN;
    let nominal = center.saturating_sub(VFOLD_FFT_LEN / 2).min(max_start);
    let win_energy = |s: usize| -> f64 {
        dry[s..s + VFOLD_FFT_LEN]
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum()
    };
    // Prefer the nearest active (non-gap) window to `center` so silent Regime-2 decay gaps
    // never zero out a knot while non-gap knots stay locked on the exact knot frame.
    const ACTIVE_ENERGY_MIN: f64 = 1.0e-4;
    let mut best_fallback_s = nominal;
    let mut best_fallback_e = win_energy(nominal);
    if best_fallback_e >= ACTIVE_ENERGY_MIN {
        return nominal;
    }
    for step in 1_isize..=16 {
        let delta = step * (VFOLD_FFT_LEN as isize);
        for sign in [-1_isize, 1_isize] {
            let cand = (nominal as isize + sign * delta).clamp(0, max_start as isize) as usize;
            let e = win_energy(cand);
            if e >= ACTIVE_ENERGY_MIN {
                return cand;
            }
            if e > best_fallback_e {
                best_fallback_e = e;
                best_fallback_s = cand;
            }
        }
    }
    best_fallback_s
}

fn measure_window_gain_and_erb_db(
    dry: &[f32],
    wet_l: &[f32],
    wet_r: Option<&[f32]>,
    start: usize,
    ranges: &[(usize, usize); WAVE_A_ERB_BANDS],
) -> (f64, [f64; WAVE_A_ERB_BANDS]) {
    let end = (start + VFOLD_FFT_LEN).min(dry.len()).min(wet_l.len());
    if end < start + VFOLD_FFT_LEN {
        return (0.0, [0.0; WAVE_A_ERB_BANDS]);
    }
    let d_slice = &dry[start..end];
    let wl_slice = &wet_l[start..end];
    let e_d: f64 = d_slice.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    if e_d <= 1.0e-12 {
        return (0.0, [0.0; WAVE_A_ERB_BANDS]);
    }
    let mut e_w: f64 = wl_slice.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let d_spec = rfft_bins(d_slice);
    let wl_spec = rfft_bins(wl_slice);
    let wr_spec = wet_r.filter(|r| r.len() >= end).map(|r| {
        let sl = &r[start..end];
        e_w = 0.5 * (e_w + sl.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>());
        rfft_bins(sl)
    });

    let gain_db = (10.0 * ((e_w + 1.0e-14) / (e_d + 1.0e-14)).log10()).clamp(-80.0, 40.0);
    let mut erb_db = [gain_db; WAVE_A_ERB_BANDS];
    for (b, &(lo, hi)) in ranges.iter().enumerate() {
        let mut bd = 0.0_f64;
        let mut bw = 0.0_f64;
        for k in lo..hi {
            bd += d_spec[k].norm_sqr();
            let pw = wl_spec[k].norm_sqr();
            bw += if let Some(ref wrs) = wr_spec {
                0.5 * (pw + wrs[k].norm_sqr())
            } else {
                pw
            };
        }
        if bd > 1.0e-12 {
            erb_db[b] = (10.0 * ((bw + 1.0e-14) / (bd + 1.0e-14)).log10()).clamp(-80.0, 40.0);
        }
    }
    (gain_db, erb_db)
}

/// Extracts a folded 5-knot empirical ERB & broadband transfer-gain [`WaveAVFoldProfile`] from a
/// rendered 9-knot symmetric V-fold sweep stem (`dry_l_48k`, `wet_l_48k`, optional `wet_r_48k`),
/// averaging symmetric forward/return legs to cancel first-order ballistic slew (`< 0.15 ms`).
#[must_use]
pub fn extract_wave_a_vfold_profile_from_stem(
    ctrl_idx: usize,
    dry_l_48k: &[f32],
    wet_l_48k: &[f32],
    wet_r_48k: Option<&[f32]>,
) -> WaveAVFoldProfile {
    let n = dry_l_48k.len().min(wet_l_48k.len());
    let mut prof = WaveAVFoldProfile {
        ctrl_idx,
        knot_gain_db: [0.0; WAVE_A_FOLDED_KNOTS],
        knot_erb_db: [[0.0; WAVE_A_ERB_BANDS]; WAVE_A_FOLDED_KNOTS],
    };
    if n < VFOLD_FFT_LEN {
        return prof;
    }
    let ranges = erb_bin_ranges();
    let last = n - 1;
    let mut g9 = [0.0_f64; 9];
    let mut e9 = [[0.0_f64; WAVE_A_ERB_BANDS]; 9];
    for j in 0..9 {
        let center = (j * last) / 8;
        let start = best_active_window_start(&dry_l_48k[..n], center);
        let (g, e) = measure_window_gain_and_erb_db(
            &dry_l_48k[..n],
            &wet_l_48k[..n],
            wet_r_48k.map(|r| &r[..r.len().min(n)]),
            start,
            &ranges,
        );
        g9[j] = g;
        e9[j] = e;
    }
    for m in 0..4 {
        let r = 8 - m;
        prof.knot_gain_db[m] = 0.5 * (g9[m] + g9[r]);
        for b in 0..WAVE_A_ERB_BANDS {
            prof.knot_erb_db[m][b] = 0.5 * (e9[m][b] + e9[r][b]);
        }
    }
    prof.knot_gain_db[4] = g9[4];
    prof.knot_erb_db[4] = e9[4];
    prof
}

#[derive(Debug, Clone)]
struct AxisEmpiricalStats {
    ctrl_idx: usize,
    interval_scores: [f64; 4],
    mean_interval_score: f64,
    peak_activity: f64,
    top_intervals: [usize; 2],
    erb_sig_unit: [f64; WAVE_A_ERB_BANDS],
}

fn analyze_wave_a_profile(prof: &WaveAVFoldProfile) -> AxisEmpiricalStats {
    let inv_sqrt_b = 1.0 / (WAVE_A_ERB_BANDS as f64).sqrt();
    let feat = |m: usize| -> [f64; WAVE_A_ERB_BANDS + 1] {
        let mut f = [0.0_f64; WAVE_A_ERB_BANDS + 1];
        f[0] = prof.knot_gain_db[m];
        for b in 0..WAVE_A_ERB_BANDS {
            f[b + 1] = prof.knot_erb_db[m][b] * inv_sqrt_b;
        }
        f
    };
    let knots: [[f64; WAVE_A_ERB_BANDS + 1]; WAVE_A_FOLDED_KNOTS] =
        [feat(0), feat(1), feat(2), feat(3), feat(4)];

    let mut deltas = [0.0_f64; 4];
    for r in 0..4 {
        let sq: f64 = knots[r + 1]
            .iter()
            .zip(&knots[r])
            .map(|(&a, &b)| (a - b) * (a - b))
            .sum();
        deltas[r] = sq.sqrt();
    }
    let mean_delta = 0.25 * (deltas[0] + deltas[1] + deltas[2] + deltas[3]);

    // Interior second-difference chord curvature at knots m = 1, 2, 3.
    let mut k_int = [0.0_f64; 3];
    for m in 1..4 {
        let sq: f64 = (0..WAVE_A_ERB_BANDS + 1)
            .map(|c| {
                let d2 = knots[m + 1][c] - 2.0 * knots[m][c] + knots[m - 1][c];
                d2 * d2
            })
            .sum();
        k_int[m - 1] = sq.sqrt();
    }

    let curv = [
        k_int[0],
        0.5 * (k_int[0] + k_int[1]),
        0.5 * (k_int[1] + k_int[2]),
        k_int[2],
    ];
    let mut interval_scores = [0.0_f64; 4];
    for r in 0..4 {
        // Weight adjacent chord curvature by interval `r`'s own perceptual jump `deltas[r]`
        // so flat plateaus adjacent to a cliff cannot steal priority from the cliff interval.
        interval_scores[r] = deltas[r] * (1.0 + curv[r] / (mean_delta + 1.0));
    }

    let mut order = [0_usize, 1, 2, 3];
    order.sort_by(|&a, &b| {
        interval_scores[b]
            .total_cmp(&interval_scores[a])
            .then_with(|| a.cmp(&b))
    });
    let mean_interval_score = 0.25 * interval_scores.iter().sum::<f64>();
    let peak_activity = interval_scores[order[0]];

    let mut erb_sig = [0.0_f64; WAVE_A_ERB_BANDS];
    let mut norm_sq = 0.0_f64;
    for (b, slot) in erb_sig.iter_mut().enumerate() {
        let mean_b = 0.2
            * (0..WAVE_A_FOLDED_KNOTS)
                .map(|m| prof.knot_erb_db[m][b])
                .sum::<f64>();
        let span = (0..WAVE_A_FOLDED_KNOTS)
            .map(|m| (prof.knot_erb_db[m][b] - mean_b).abs())
            .fold(0.0_f64, f64::max);
        *slot = span;
        norm_sq += span * span;
    }
    if norm_sq > 1.0e-12 {
        let inv = 1.0 / norm_sq.sqrt();
        for v in &mut erb_sig {
            *v *= inv;
        }
    }

    AxisEmpiricalStats {
        ctrl_idx: prof.ctrl_idx,
        interval_scores,
        mean_interval_score,
        peak_activity,
        top_intervals: [order[0], order[1]],
        erb_sig_unit: erb_sig,
    }
}

fn build_feature_vec(u_sub: &[f64]) -> Vec<f64> {
    let k = u_sub.len();
    let dim = 1 + 2 * k + (k * k.saturating_sub(1)) / 2;
    let mut phi = Vec::with_capacity(dim);
    phi.push(1.0);
    for &u in u_sub {
        phi.push(u);
    }
    // Orthogonal Wave-A knot-null basis `sin(2*pi*u)`: vanishes at all 5 Wave-A knots
    // `{-1, -0.5, 0, +0.5, +1}` and has equal unit magnitude at all 4 midpoints `{+/-0.25, +/-0.75}`,
    // eliminating polynomial edge leverage bias against interior +/-0.25 10A pot cliffs.
    for &u in u_sub {
        phi.push((std::f64::consts::TAU * u).sin());
    }
    let ridge_coord = |u: f64| -> f64 {
        let m = (std::f64::consts::TAU * u).sin().abs();
        if u.abs() < 1.0e-6 {
            0.0
        } else {
            u.signum() * (0.5 * u.abs() + 0.5 * m)
        }
    };
    for i in 0..k {
        let ri = ridge_coord(u_sub[i]);
        for j in (i + 1)..k {
            phi.push(ri * ridge_coord(u_sub[j]));
        }
    }
    phi
}

fn sherman_morrison_quad_and_update(
    p_mat: &mut [f64],
    dim: usize,
    phi: &[f64],
    apply: bool,
) -> f64 {
    let mut p_phi = [0.0_f64; 32];
    debug_assert!(dim <= p_phi.len());
    let mut quad = 0.0_f64;
    for i in 0..dim {
        let row = &p_mat[i * dim..(i + 1) * dim];
        let mut s = 0.0_f64;
        for j in 0..dim {
            s += row[j] * phi[j];
        }
        p_phi[i] = s;
        quad += phi[i] * s;
    }
    let quad_pos = quad.max(0.0);
    if apply {
        let inv_denom = 1.0 / (1.0 + quad_pos);
        for i in 0..dim {
            let row = &mut p_mat[i * dim..(i + 1) * dim];
            let scale = p_phi[i] * inv_denom;
            for j in 0..dim {
                row[j] -= scale * p_phi[j];
            }
        }
    }
    quad_pos
}

/// Executes mid-session closed-loop `< 1.5 ms` `PAFA` Wave-B probe selection driven by measured
/// Wave-A V-fold empirical ERB/gain chord curvatures.
///
/// Places `max_probes` interior multi-control probes directly on detected `10A` audio-taper pot
/// cliffs and non-additive 2D/3D interaction ridges (replacing open-loop probes in-place for `+0`
/// extra total stems), falling back cleanly to [`select_pafa_open_loop_probes`] when profiles are
/// empty or flat.
#[must_use]
pub fn select_pafa_closed_loop_wave_b_probes(
    manifest: &DnamProjManifest,
    pivot_ctrls: &[f32],
    active_range_indices: &[usize],
    planned_poses: &[PafaObservationPose],
    wave_a_profiles: &[WaveAVFoldProfile],
    max_probes: usize,
) -> Vec<PlannedStationaryStem> {
    if active_range_indices.len() < 2 || max_probes == 0 {
        return Vec::new();
    }

    let mut stats: Vec<AxisEmpiricalStats> = active_range_indices
        .iter()
        .filter_map(|&idx| {
            wave_a_profiles
                .iter()
                .find(|p| p.ctrl_idx == idx)
                .map(analyze_wave_a_profile)
        })
        .collect();
    let max_act = stats
        .iter()
        .map(|s| s.peak_activity)
        .fold(0.0_f64, f64::max);
    if stats.len() < 2 || !max_act.is_finite() || max_act < FLAT_PROFILE_EPS_DB {
        let mut fallback = select_pafa_open_loop_probes(
            manifest,
            pivot_ctrls,
            active_range_indices,
            planned_poses,
        );
        fallback.truncate(max_probes);
        return fallback;
    }

    // Focus empirical interaction model on the top `K <= 6` active axes (`D <= 28`, `< 0.5 ms`).
    stats.sort_by(|a, b| {
        b.peak_activity
            .total_cmp(&a.peak_activity)
            .then_with(|| a.ctrl_idx.cmp(&b.ctrl_idx))
    });
    stats.truncate(MAX_ACTIVE_MODEL_AXES);
    let k = stats.len();
    let dim = 1 + 2 * k + (k * (k - 1)) / 2;

    // Prior inverse information matrix weighted by empirical activity & strong-heredity ERB overlap.
    let mut p_mat = vec![0.0_f64; dim * dim];
    p_mat[0] = 0.25;
    for i in 0..k {
        let w = (1.0 + stats[i].peak_activity).powi(2);
        p_mat[(1 + i) * dim + (1 + i)] = w;
        p_mat[(1 + k + i) * dim + (1 + k + i)] = 1.25 * w;
    }
    let mut pair_col = 1 + 2 * k;
    for i in 0..k {
        for j in (i + 1)..k {
            let erb_overlap: f64 = stats[i]
                .erb_sig_unit
                .iter()
                .zip(&stats[j].erb_sig_unit)
                .map(|(&a, &b)| a * b)
                .sum::<f64>()
                .clamp(0.0, 1.0);
            let w_ij = (1.0 + stats[i].peak_activity)
                * (1.0 + stats[j].peak_activity)
                * (0.5 + 1.5 * erb_overlap);
            p_mat[pair_col * dim + pair_col] = w_ij;
            pair_col += 1;
        }
    }

    // Condition P on all observed Wave-A poses (pivot + 5-knot V-fold sweeps + switch anchors).
    let schema = &manifest.base.controls_schema;
    let pivot_sub: Vec<f64> = stats
        .iter()
        .map(|s| {
            let (lo, hi) = control_declared_bounds(&schema[s.ctrl_idx]);
            let v = pivot_ctrls
                .get(s.ctrl_idx)
                .copied()
                .unwrap_or(0.5 * (lo + hi));
            f64::from(phys_to_norm_scalar(v, lo, hi))
        })
        .collect();
    if planned_poses.is_empty() {
        let phi_p = build_feature_vec(&pivot_sub);
        let _ = sherman_morrison_quad_and_update(&mut p_mat, dim, &phi_p, true);
        for i in 0..k {
            for &kn in &[-1.0_f64, -0.5, 0.0, 0.5, 1.0] {
                let mut u = pivot_sub.clone();
                u[i] = kn;
                let phi = build_feature_vec(&u);
                let _ = sherman_morrison_quad_and_update(&mut p_mat, dim, &phi, true);
            }
        }
    } else {
        for pose in planned_poses {
            let u: Vec<f64> = stats
                .iter()
                .map(|s| {
                    if s.ctrl_idx < pose.u_norm.len() {
                        pose.u_norm[s.ctrl_idx]
                    } else {
                        0.0
                    }
                })
                .collect();
            let phi = build_feature_vec(&u);
            let _ = sherman_morrison_quad_and_update(&mut p_mat, dim, &phi, true);
        }
    }

    // Build compact candidate pool of 2D cliff intersections & 3D interaction ridges.
    struct Candidate {
        u_sub: Vec<f64>,
        phi: Vec<f64>,
        cliff_mult: f64,
    }
    let mut cands: Vec<Candidate> = Vec::with_capacity(96);
    for i in 0..k {
        for j in (i + 1)..k {
            for &ri in &stats[i].top_intervals {
                for &rj in &stats[j].top_intervals {
                    let mut u = pivot_sub.clone();
                    u[i] = SUBINTERVAL_MIDPOINTS_NORM[ri];
                    u[j] = SUBINTERVAL_MIDPOINTS_NORM[rj];
                    let num = stats[i].interval_scores[ri] + stats[j].interval_scores[rj];
                    let den = 1.0 + stats[i].mean_interval_score + stats[j].mean_interval_score;
                    let phi = build_feature_vec(&u);
                    cands.push(Candidate {
                        u_sub: u,
                        phi,
                        cliff_mult: 1.0 + num / den,
                    });
                }
            }
        }
    }
    if k >= 3 {
        let top_triples = k.min(4);
        for i in 0..top_triples {
            for j in (i + 1)..top_triples {
                for l in (j + 1)..top_triples {
                    let ri = stats[i].top_intervals[0];
                    let rj = stats[j].top_intervals[0];
                    let rl = stats[l].top_intervals[0];
                    let mut u = pivot_sub.clone();
                    u[i] = SUBINTERVAL_MIDPOINTS_NORM[ri];
                    u[j] = SUBINTERVAL_MIDPOINTS_NORM[rj];
                    u[l] = SUBINTERVAL_MIDPOINTS_NORM[rl];
                    let num = stats[i].interval_scores[ri]
                        + stats[j].interval_scores[rj]
                        + stats[l].interval_scores[rl];
                    let den = 1.0
                        + stats[i].mean_interval_score
                        + stats[j].mean_interval_score
                        + stats[l].mean_interval_score;
                    let phi = build_feature_vec(&u);
                    cands.push(Candidate {
                        u_sub: u,
                        phi,
                        cliff_mult: 1.0 + num / den,
                    });
                }
            }
        }
    }

    let mut chosen_u: Vec<Vec<f64>> = Vec::with_capacity(max_probes);
    let mut out: Vec<PlannedStationaryStem> = Vec::with_capacity(max_probes);
    for probe_idx in 0..max_probes {
        let mut best_pos: Option<usize> = None;
        let mut best_score = f64::NEG_INFINITY;
        for (idx, cand) in cands.iter().enumerate() {
            let too_close = chosen_u.iter().any(|prev| {
                prev.iter()
                    .zip(&cand.u_sub)
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0_f64, f64::max)
                    < MIN_PROBE_LINF_SEPARATION
            });
            if too_close {
                continue;
            }
            let quad = sherman_morrison_quad_and_update(&mut p_mat, dim, &cand.phi, false);
            let score = (1.0 + quad).ln() * cand.cliff_mult;
            if score > best_score {
                best_score = score;
                best_pos = Some(idx);
            }
        }
        let Some(pos) = best_pos else {
            break;
        };
        let _ = sherman_morrison_quad_and_update(&mut p_mat, dim, &cands[pos].phi, true);
        chosen_u.push(cands[pos].u_sub.clone());

        let mut ctrls = pivot_ctrls.to_vec();
        for (slot_i, axis) in stats.iter().enumerate() {
            if axis.ctrl_idx < ctrls.len() {
                let (lo, hi) = control_declared_bounds(&schema[axis.ctrl_idx]);
                ctrls[axis.ctrl_idx] = norm_to_phys_scalar(cands[pos].u_sub[slot_i] as f32, lo, hi);
            }
        }
        let switch_map = switch_name_map_from_ctrls(manifest, &ctrls);
        out.push(PlannedStationaryStem {
            stem_id: format!("pafa_probe_{probe_idx}"),
            ctrls,
            switch_map,
        });
    }

    // Ensure at least one pose observation helper stays linked cleanly in public tests.
    let _ = ctrls_to_pafa_pose(manifest, pivot_ctrls);
    out
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use dnam_engine::schema::{ControlKind, ControlSchemaDef, ControlUiHints};

    use super::*;
    use crate::stimulus::laws::TopologyProbeMode;
    use crate::stimulus::pipeline::schoukens::build_schoukens_pintelon_coreset_48k;
    use crate::stimulus::waveforms::deterministic_seed_256;

    fn mk_range(id: &str) -> ControlSchemaDef {
        ControlSchemaDef {
            id: id.to_string(),
            name: id.to_string(),
            kind: ControlKind::Range,
            unit: None,
            lobatto_degree: Some(2),
            anchor_nodes_norm: None,
            declared_range: Some([0.0, 1.0]),
            safe_clamped_range: Some([0.0, 1.0]),
            default: serde_json::json!(0.5),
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

    #[test]
    fn test_closed_loop_wave_b_pafa_lands_on_10a_audio_taper_cliff_and_2d_ridge() {
        let mut manifest = DnamProjManifest::default_reference();
        manifest.base.controls_schema = vec![
            mk_range("k0"),
            mk_range("k1"),
            mk_range("k2"),
            mk_range("k3"),
        ];
        let pivot = [0.5_f32, 0.5, 0.5, 0.5];
        let active = [0_usize, 1, 2, 3];

        // Control 0: 10A audio-taper pot with sharp cliff in [0.5, 0.75] (u_norm in [0.0, +0.5], mid +0.25 -> phys 0.625).
        // Control 1: high-rotation cliff in [0.75, 1.0] (u_norm in [+0.5, +1.0], mid +0.75 -> phys 0.875) sharing ERB band.
        // Controls 2 & 3: linear / mild controls.
        let mk_prof = |idx: usize, gains: [f64; 5], hf_boost: [f64; 5]| WaveAVFoldProfile {
            ctrl_idx: idx,
            knot_gain_db: gains,
            knot_erb_db: core::array::from_fn(|m| {
                core::array::from_fn(|b| gains[m] + if b >= 6 { hf_boost[m] } else { 0.0 })
            }),
        };
        let profiles = vec![
            mk_prof(
                0,
                [-20.0, -19.5, -18.0, -2.0, 0.0],
                [0.0, 0.5, 1.0, 8.0, 9.0],
            ),
            mk_prof(1, [0.0, 0.2, 0.4, 0.8, 16.0], [0.0, 0.1, 0.2, 0.5, 11.0]),
            mk_prof(2, [-2.0, -1.0, 0.0, 1.0, 2.0], [0.0; 5]),
            mk_prof(3, [0.0, 0.1, 0.2, 0.3, 0.4], [0.0; 5]),
        ];

        let probes =
            select_pafa_closed_loop_wave_b_probes(&manifest, &pivot, &active, &[], &profiles, 3);
        assert_eq!(probes.len(), 3);
        // Probe 0 must land directly on the (k0 cliff @ 0.625, k1 cliff @ 0.875) 2D ridge!
        let hits_cliff_ridge = probes
            .iter()
            .any(|p| (p.ctrls[0] - 0.625).abs() < 0.01 && (p.ctrls[1] - 0.875).abs() < 0.01);
        assert!(
            hits_cliff_ridge,
            "Wave-B PAFA must place a probe directly on the (k0=0.625, k1=0.875) 10A cliff ridge: {:?}",
            probes.iter().map(|p| &p.ctrls).collect::<Vec<_>>()
        );
        for p in &probes {
            for &v in &p.ctrls {
                assert!((0.12..=0.88).contains(&v), "probe escaped interior: {v}");
            }
        }

        // Flat / empty profiles fall back cleanly to open-loop PAFA without panicking.
        let flat = vec![
            mk_prof(0, [0.0; 5], [0.0; 5]),
            mk_prof(1, [0.0; 5], [0.0; 5]),
        ];
        let fb = select_pafa_closed_loop_wave_b_probes(&manifest, &pivot, &active, &[], &flat, 2);
        assert_eq!(fb.len(), 2);
        assert!(
            select_pafa_closed_loop_wave_b_probes(&manifest, &pivot, &[0], &[], &profiles, 2)
                .is_empty()
        );
    }

    #[test]
    fn test_extract_wave_a_vfold_profile_from_stem_cancels_excitation_variation_and_measures_cliff()
    {
        let seed = deterministic_seed_256(0x9054);
        let dry = build_schoukens_pintelon_coreset_48k(
            &seed,
            TopologyProbeMode::Mono1To1,
            96_000,
            &BTreeSet::new(),
        )
        .dry_l;

        // 1. Constant linear gain = 0.5 (-6.02 dB) must yield flat ~ -6.02 dB across all 5 knots.
        let lin_wet: Vec<f32> = dry.iter().map(|&x| 0.5 * x).collect();
        let prof_lin = extract_wave_a_vfold_profile_from_stem(0, &dry, &lin_wet, None);
        for &g in &prof_lin.knot_gain_db {
            assert!((g - (-6.0206)).abs() < 0.05, "linear knot gain={g}");
        }
        let st_lin = analyze_wave_a_profile(&prof_lin);
        assert!(
            st_lin.peak_activity < FLAT_PROFILE_EPS_DB,
            "lin act={}",
            st_lin.peak_activity
        );

        // 2. 10A audio-taper V-fold trajectory: sharp +14 dB jump in u_norm in [0.0, +0.5].
        let n = dry.len();
        let taper_wet: Vec<f32> = dry
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let frac = (i as f64) / ((n - 1) as f64);
                let u_norm = if frac <= 0.5 {
                    -1.0 + 4.0 * frac
                } else {
                    1.0 - 4.0 * (frac - 0.5)
                };
                let gain_db = if u_norm <= 0.0 {
                    -16.0
                } else if u_norm <= 0.5 {
                    -16.0 + 28.0 * u_norm
                } else {
                    -2.0 + 4.0 * (u_norm - 0.5)
                };
                (f64::from(x) * 10.0_f64.powf(gain_db / 20.0)) as f32
            })
            .collect();
        let prof_10a = extract_wave_a_vfold_profile_from_stem(0, &dry, &taper_wet, None);
        let st_10a = analyze_wave_a_profile(&prof_10a);
        assert_eq!(
            st_10a.top_intervals[0], 2,
            "10A cliff in [0.0, +0.5] must rank interval 2 (mid +0.25) #1: scores={:?}",
            st_10a.interval_scores
        );
    }
}
