//! Cross-stem `1.5-Entmax` residual-peak upper-strip partitioning and submodular Key-Query `9x9`
//! Sherman–Morrison `z_head`-leverage × residual cross-attention (`ADR-0030`,
//! `ref[train.pipeline.joint-qat-monotone-and-stat]`, `ref[train.pipeline.offline-attention]`).

use crate::linalg::entmax::entmax15_forward_into;
use crate::losses::fft::Radix2FftPlan;
use crate::perceptual::erblet::erb_to_hz;
use crate::solver::vector_fit::hz_to_erb;

/// `ReferencePivot` anchor floor (`0.30`) inside cross-stem upper-tier residual-peak attention.
pub const RESIDUAL_PEAK_PIVOT_FLOOR: f64 = 0.30;
/// Excess residual salience share (`0.70 = 1.0 - 0.30`) allocated via `1.5-Entmax`.
pub const RESIDUAL_PEAK_EXCESS_SHARE: f64 = 1.0 - RESIDUAL_PEAK_PIVOT_FLOOR;
/// Default temperature $\tau_{\text{pack}} = 0.50$ for cross-stem residual-excess `1.5-Entmax`.
pub const RESIDUAL_PEAK_TAU: f64 = 0.50;
/// Minimum octave separation (`>= 0.25` oct) enforced between all `4 * |new_strips|` ERB peaks.
pub const RESIDUAL_PEAK_MIN_SEP_OCT: f64 = 0.25;
/// Pre-clip `stages_l[0..4]` alternating octave stagger step (`±0.18 * s_local`).
pub const UPPER_STRIP_PRE_OCT_STEP: f64 = 0.18;
/// Base input/drive scale factor for `s_local = 0` (`0.75 * 1.35^s_local`).
pub const UPPER_STRIP_DRIVE_BASE: f64 = 0.75;
/// Per-strip geometric drive multiplier (`1.35^s_local`) eliminating multi-strip collinearity.
pub const UPPER_STRIP_DRIVE_RATIO: f64 = 1.35;

/// Maximum number of stationary + causal V-fold observations selected for upper-strip `w_ro_head`.
pub const MAX_MODULATED_OBSERVATIONS: usize = 16;
/// Maximum Key-Query leverage dimension (`9` for `[1, z_head[0..8]]`, `8` when muted default).
pub const LEVERAGE_ATTENTION_MAX_DIM: usize = 9;
/// Fine ERB grid bin count used for `4 * |new_strips|` peak allocation (`<= 16` peaks).
const NUM_PEAK_ERB_BINS: usize = 64;

const _: () = assert!((RESIDUAL_PEAK_PIVOT_FLOOR + RESIDUAL_PEAK_EXCESS_SHARE) == 1.0);
const _: () = assert!(RESIDUAL_PEAK_TAU > 0.0 && RESIDUAL_PEAK_MIN_SEP_OCT >= 0.25);
const _: () = assert!(UPPER_STRIP_DRIVE_BASE > 0.0 && UPPER_STRIP_DRIVE_RATIO > 1.0);
const _: () = assert!(MAX_MODULATED_OBSERVATIONS == 16 && LEVERAGE_ATTENTION_MAX_DIM == 9);

/// Computes cross-stem `1.5-Entmax` residual salience weights blending a `0.30` `ReferencePivot`
/// anchor floor with `0.70` excess-residual `1.5-Entmax` attention (`sum == 1.0`).
#[must_use]
pub fn compute_cross_stem_residual_salience(
    excess_scores: &[f64],
    pivot_idx: Option<usize>,
    tau: f64,
) -> Vec<f64> {
    let n = excess_scores.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![1.0];
    }
    let inv_tau = 1.0 / tau.max(1.0e-3);
    let logits: Vec<f64> = excess_scores
        .iter()
        .map(|&e| {
            if e.is_finite() {
                e.max(0.0) * inv_tau
            } else {
                0.0
            }
        })
        .collect();
    let mut tilde = vec![0.0_f64; n];
    let mut q_buf = vec![0.0_f64; n];
    let mut scratch = Vec::with_capacity(n);
    if entmax15_forward_into(&logits, &mut tilde, &mut q_buf, &mut scratch).is_err() {
        tilde.fill(1.0 / (n as f64));
    }

    if let Some(p_idx) = pivot_idx.filter(|&i| i < n) {
        let mut alpha = vec![0.0_f64; n];
        for i in 0..n {
            alpha[i] = RESIDUAL_PEAK_EXCESS_SHARE * tilde[i];
        }
        alpha[p_idx] += RESIDUAL_PEAK_PIVOT_FLOOR;
        alpha
    } else {
        tilde
    }
}

/// Returns staggered `(pre_clip_oct_offset, drive_scale)` for upper strip index `s_local`:
/// alternating `±0.18 * s_local` octave offset and `0.75 * 1.35^s_local` drive/input scale.
#[inline]
#[must_use]
pub fn upper_strip_stagger_params(s_local: usize) -> (f64, f64) {
    let sign = if s_local.is_multiple_of(2) { 1.0 } else { -1.0 };
    let oct_offset = sign * UPPER_STRIP_PRE_OCT_STEP * (s_local as f64);
    let drive_scale = UPPER_STRIP_DRIVE_BASE * UPPER_STRIP_DRIVE_RATIO.powi(s_local as i32);
    (oct_offset, drive_scale)
}

/// Accumulates the attention-weighted stereo residual PSD over `attended_residuals`
/// `(res_l, res_r, alpha_p)`, selects `4 * num_new_strips` distinct ERB peaks separated by at
/// least `0.25` octaves, and partitions them into disjoint interleaved ascending quartets
/// `peaks[s_local + l * num_new_strips]` (`ref[train.pipeline.offline-attention]`).
#[must_use]
pub fn allocate_non_collinear_upper_strip_peaks(
    attended_residuals: &[(&[f64], &[f64], f64)],
    sample_rate_hz: f64,
    num_new_strips: usize,
) -> Vec<[f64; 4]> {
    if num_new_strips == 0 {
        return Vec::new();
    }
    let sr = sample_rate_hz.max(8_000.0);
    let f_lo = 60.0_f64;
    let f_hi = 14_000.0_f64.min(0.45 * sr).max(2_000.0);
    let erb_lo = hz_to_erb(f_lo);
    let erb_hi = hz_to_erb(f_hi);
    let erb_step = (erb_hi - erb_lo) / ((NUM_PEAK_ERB_BINS - 1) as f64);
    let bin_freqs: [f64; NUM_PEAK_ERB_BINS] =
        core::array::from_fn(|b| erb_to_hz(erb_lo + (b as f64) * erb_step).clamp(f_lo, f_hi));

    let mut psd_acc = [0.0_f64; NUM_PEAK_ERB_BINS];
    for &(res_l, res_r, alpha) in attended_residuals {
        if !alpha.is_finite() || alpha <= 0.0 {
            continue;
        }
        let n_act = res_l.len().min(res_r.len());
        if n_act < 64 {
            continue;
        }
        let n_fft = n_act.next_power_of_two().clamp(256, 16_384);
        let Ok(plan) = Radix2FftPlan::new(n_fft) else {
            continue;
        };
        let len_use = n_act.min(n_fft);
        let mut re = vec![0.0_f64; n_fft];
        let mut im = vec![0.0_f64; n_fft];
        re[..len_use].copy_from_slice(&res_l[..len_use]);
        im[..len_use].copy_from_slice(&res_r[..len_use]);
        plan.fft_in_place(&mut re, &mut im);

        let df = sr / (n_fft as f64);
        let half = n_fft / 2;
        let mut local_psd = [0.0_f64; NUM_PEAK_ERB_BINS];
        let mut local_sum = 0.0_f64;
        for k in 1..half {
            let f = (k as f64) * df;
            if f < f_lo * 0.85 || f > f_hi {
                continue;
            }
            let km = n_fft - k;
            let xl_r = 0.5 * (re[k] + re[km]);
            let xl_i = 0.5 * (im[k] - im[km]);
            let xr_r = 0.5 * (im[k] + im[km]);
            let xr_i = 0.5 * (re[km] - re[k]);
            let p = xl_r * xl_r + xl_i * xl_i + xr_r * xr_r + xr_i * xr_i;
            let b = (((hz_to_erb(f) - erb_lo) / erb_step).round() as isize)
                .clamp(0, (NUM_PEAK_ERB_BINS - 1) as isize) as usize;
            local_psd[b] += p;
            local_sum += p;
        }
        if local_sum > 1.0e-18 {
            let inv = alpha / local_sum;
            for b in 0..NUM_PEAK_ERB_BINS {
                psd_acc[b] += local_psd[b] * inv;
            }
        }
    }

    let k_peaks = 4 * num_new_strips;
    let mut ranked: Vec<(usize, f64)> = psd_acc.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut chosen: Vec<f64> = Vec::with_capacity(k_peaks);
    let separated = |cand_hz: f64, picked: &[f64]| -> bool {
        let log_c = cand_hz.log2();
        picked
            .iter()
            .all(|&p| (log_c - p.log2()).abs() >= RESIDUAL_PEAK_MIN_SEP_OCT - 1.0e-9)
    };

    for (b, energy) in ranked {
        if energy <= 0.0 {
            continue;
        }
        let f = bin_freqs[b];
        if separated(f, &chosen) {
            chosen.push(f);
            if chosen.len() == k_peaks {
                break;
            }
        }
    }

    // Fill any remaining peak slots deterministically across a log-uniform grid respecting
    // the exact `>= 0.25`-octave mutual separation constraint.
    if chosen.len() < k_peaks {
        let log_lo = f_lo.log2();
        let log_hi = f_hi.log2();
        let grid_n = (k_peaks * 8).max(64);
        for g in 0..grid_n {
            if chosen.len() == k_peaks {
                break;
            }
            let frac = (g as f64 + 0.5) / (grid_n as f64);
            let f = (log_lo + frac * (log_hi - log_lo)).exp2().clamp(f_lo, f_hi);
            if separated(f, &chosen) {
                chosen.push(f);
            }
        }
        // Fallback if `k_peaks` exceeds octave span density (never reached for <= 16 peaks).
        while chosen.len() < k_peaks {
            let frac = (chosen.len() as f64 + 0.5) / (k_peaks as f64);
            chosen.push((log_lo + frac * (log_hi - log_lo)).exp2().clamp(f_lo, f_hi));
        }
    }

    chosen.sort_by(f64::total_cmp);
    let mut per_strip = Vec::with_capacity(num_new_strips);
    for s_local in 0..num_new_strips {
        let quartet = [
            chosen[s_local],
            chosen[s_local + num_new_strips],
            chosen[s_local + 2 * num_new_strips],
            chosen[s_local + 3 * num_new_strips],
        ];
        per_strip.push(quartet);
    }
    per_strip
}

/// Candidate observation row for Key-Query `z_head`-leverage × residual cross-attention.
#[derive(Clone, Copy, Debug)]
pub struct LeverageAttentionCandidate {
    /// Active key prefix `key[..d_z]` (`[1, z_head[0..8]]` for `d_z = 9`, or `z_head[0..8]` for `d_z = 8`).
    pub key: [f64; LEVERAGE_ATTENTION_MAX_DIM],
    /// Non-negative previous-tier residual salience $r_w \ge 0$.
    pub salience: f64,
    /// Base regression weight (`4.0` muted default, `2.0` pivot, or clamped `stem_weight`).
    pub base_weight: f64,
    /// Whether this observation is pinned into the initial precision basis (`ReferencePivot` or muted default).
    pub pinned: bool,
    /// Marks a pinned muted `DefaultOrigin` observation enforcing hard weight floor `>= 4.0`.
    pub is_muted_default: bool,
    /// Marks a pinned `ReferencePivot` observation enforcing hard weight floor `>= 2.0`.
    pub is_reference_pivot: bool,
    /// Canonical order-independent identifier `(stem_index, window_ordinal)` for `0-ULP` permutation invariance.
    pub tie_id: (u16, usize),
}

#[inline]
fn sherman_morrison_downdate(
    sigma: &mut [f64; LEVERAGE_ATTENTION_MAX_DIM * LEVERAGE_ATTENTION_MAX_DIM],
    k: &[f64; LEVERAGE_ATTENTION_MAX_DIM],
    d_z: usize,
) {
    let mut v = [0.0_f64; LEVERAGE_ATTENTION_MAX_DIM];
    for i in 0..d_z {
        let mut acc = 0.0_f64;
        let row_off = i * LEVERAGE_ATTENTION_MAX_DIM;
        for j in 0..d_z {
            acc += sigma[row_off + j] * k[j];
        }
        v[i] = acc;
    }
    let mut quad = 0.0_f64;
    for i in 0..d_z {
        quad += k[i] * v[i];
    }
    let denom = 1.0 + quad.max(0.0);
    if !denom.is_finite() || denom <= 1.0e-15 {
        return;
    }
    let inv_d = 1.0 / denom;
    for i in 0..d_z {
        let vi = v[i] * inv_d;
        for j in 0..=i {
            let next = sigma[i * LEVERAGE_ATTENTION_MAX_DIM + j] - vi * v[j];
            sigma[i * LEVERAGE_ATTENTION_MAX_DIM + j] = next;
            sigma[j * LEVERAGE_ATTENTION_MAX_DIM + i] = next;
        }
    }
}

#[inline]
fn quadratic_leverage(
    sigma: &[f64; LEVERAGE_ATTENTION_MAX_DIM * LEVERAGE_ATTENTION_MAX_DIM],
    k: &[f64; LEVERAGE_ATTENTION_MAX_DIM],
    d_z: usize,
) -> f64 {
    let mut quad = 0.0_f64;
    for i in 0..d_z {
        let ki = k[i];
        if ki == 0.0 {
            continue;
        }
        let row_off = i * LEVERAGE_ATTENTION_MAX_DIM;
        let mut row_dot = 0.0_f64;
        for j in 0..d_z {
            row_dot += sigma[row_off + j] * k[j];
        }
        quad += ki * row_dot;
    }
    quad.max(0.0)
}

/// Submodular Key-Query `9x9` (`d_z in {8, 9}`) Sherman–Morrison `z_head`-leverage × residual
/// cross-attention selector (`MAX_MODULATED_OBSERVATIONS = 16`, permutation-invariant).
///
/// Returns `(candidate_idx, attention_weight)` pairs sorted canonically by `tie_id` so downstream
/// `z_gram` / `z_rhs` accumulation is `0-ULP` invariant to input stem slice ordering.
#[must_use]
pub fn select_z_head_leverage_observations(
    candidates: &[LeverageAttentionCandidate],
    d_z: usize,
    max_select: usize,
    lambda_0: f64,
    eps_r: f64,
    tau_weight: f64,
) -> Vec<(usize, f64)> {
    let n = candidates.len();
    let dz = d_z.clamp(1, LEVERAGE_ATTENTION_MAX_DIM);
    let cap = max_select.min(n);
    if cap == 0 {
        return Vec::new();
    }

    let lam = lambda_0.max(1.0e-6);
    let eps = eps_r.max(1.0e-6);
    let mut sigma = [0.0_f64; LEVERAGE_ATTENTION_MAX_DIM * LEVERAGE_ATTENTION_MAX_DIM];
    let inv_lam = 1.0 / lam;
    for i in 0..dz {
        sigma[i * LEVERAGE_ATTENTION_MAX_DIM + i] = inv_lam;
    }

    let mut chosen_flags = vec![false; n];
    let mut selected: Vec<usize> = Vec::with_capacity(cap);

    // 1. Pin `ReferencePivot` and muted `DefaultOrigin` first in canonical `tie_id` order.
    let mut pinned_idxs: Vec<usize> = (0..n).filter(|&i| candidates[i].pinned).collect();
    pinned_idxs.sort_by_key(|&i| candidates[i].tie_id);
    for idx in pinned_idxs {
        if selected.len() >= cap {
            break;
        }
        chosen_flags[idx] = true;
        selected.push(idx);
        sherman_morrison_downdate(&mut sigma, &candidates[idx].key, dz);
    }

    // 2. Greedily maximize `(r_w + eps_r) * sqrt(k_w^T Sigma_z k_w)` with O(d_z^2) Woodbury updates.
    while selected.len() < cap {
        let mut best: Option<(usize, f64)> = None;
        for (idx, cand) in candidates.iter().enumerate() {
            if chosen_flags[idx] {
                continue;
            }
            let r_w = if cand.salience.is_finite() {
                cand.salience.max(0.0)
            } else {
                0.0
            };
            let lev = quadratic_leverage(&sigma, &cand.key, dz).sqrt();
            let score = (r_w + eps) * lev;
            let replace = match best {
                None => true,
                Some((b_idx, b_sc)) => {
                    let tol = 1.0e-12 * b_sc.abs().max(1.0);
                    score > b_sc + tol
                        || ((score - b_sc).abs() <= tol && cand.tie_id < candidates[b_idx].tie_id)
                }
            };
            if replace {
                best = Some((idx, score));
            }
        }
        let Some((pick, _)) = best else {
            break;
        };
        chosen_flags[pick] = true;
        selected.push(pick);
        sherman_morrison_downdate(&mut sigma, &candidates[pick].key, dz);
    }

    // Canonicalize output order by `tie_id` for 0-ULP permutation invariance in downstream Gram sums.
    selected.sort_by_key(|&i| candidates[i].tie_id);

    // 3. Reweight selected observations via sparse `1.5-Entmax` over log-salience while honoring
    //    hard mute (`>= 4.0`) and `ReferencePivot` (`>= 2.0`) anchor floors.
    let m_sel = selected.len();
    let inv_tau = 1.0 / tau_weight.max(1.0e-3);
    let log_sal: Vec<f64> = selected
        .iter()
        .map(|&idx| {
            let r = if candidates[idx].salience.is_finite() {
                candidates[idx].salience.max(0.0)
            } else {
                0.0
            };
            (r + eps).ln() * inv_tau
        })
        .collect();
    let mut probs = vec![0.0_f64; m_sel];
    let mut q_buf = vec![0.0_f64; m_sel];
    let mut scratch = Vec::with_capacity(m_sel);
    if entmax15_forward_into(&log_sal, &mut probs, &mut q_buf, &mut scratch).is_err() {
        probs.fill(1.0 / (m_sel as f64));
    }

    let n_sel_f = m_sel as f64;
    selected
        .into_iter()
        .zip(probs)
        .map(|(idx, alpha)| {
            let cand = &candidates[idx];
            let mult = 0.5 + 0.5 * n_sel_f * alpha;
            let mut w = cand.base_weight.max(0.1) * mult;
            if cand.is_muted_default {
                w = w.max(4.0);
            } else if cand.is_reference_pivot {
                w = w.max(2.0);
            }
            (idx, w)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn test_cross_stem_salience_and_non_collinear_peak_partitioning() {
        let w = compute_cross_stem_residual_salience(&[0.1, 1.6, 0.0, 1.2], Some(0), 0.5);
        assert_eq!(w.len(), 4);
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1.0e-12);
        assert!(w[0] >= RESIDUAL_PEAK_PIVOT_FLOOR - 1.0e-12);
        assert!(w[1] > w[3] && w[3] > w[2] && w[2] == 0.0);

        let sr = 48_000.0;
        let n = 4_096;
        let res_a: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.4 * (TAU * 180.0 * t).sin() + 0.35 * (TAU * 1_400.0 * t).cos()
            })
            .collect();
        let res_b: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.4 * (TAU * 520.0 * t).sin() + 0.35 * (TAU * 5_200.0 * t).cos()
            })
            .collect();

        for num_strips in [1_usize, 2, 4] {
            let quartets = allocate_non_collinear_upper_strip_peaks(
                &[(&res_a, &res_a, 0.45), (&res_b, &res_b, 0.55)],
                sr,
                num_strips,
            );
            assert_eq!(quartets.len(), num_strips);
            let mut all_f: Vec<f64> = quartets.iter().flatten().copied().collect();
            assert_eq!(all_f.len(), 4 * num_strips);
            // Every quartet is strictly ascending.
            for q in &quartets {
                for l in 1..4 {
                    assert!(q[l] > q[l - 1]);
                }
            }
            // All `4 * num_strips` peaks are separated by `>= 0.25` octaves!
            all_f.sort_by(f64::total_cmp);
            for pair in all_f.windows(2) {
                let oct = (pair[1] / pair[0]).log2();
                assert!(
                    oct >= RESIDUAL_PEAK_MIN_SEP_OCT - 1.0e-6,
                    "peaks too close for strips={num_strips}: {} vs {} ({oct:.4} oct)",
                    pair[0],
                    pair[1]
                );
            }
        }

        // Verify stagger parameters for 4 strips are distinct and match `0.75 * 1.35^s_local`.
        for s in 0..4 {
            let (oct, drv) = upper_strip_stagger_params(s);
            assert!((drv - 0.75 * 1.35_f64.powi(s as i32)).abs() < 1.0e-12);
            if s > 0 {
                assert!(oct.abs() >= 0.18 - 1.0e-12);
            }
        }
    }

    #[test]
    fn test_woodbury_leverage_selects_trailing_orthogonal_probes_and_is_permutation_invariant() {
        // Construct 20 candidates: 1 pinned pivot + 12 redundant clones along axis 0 + 7 trailing
        // orthogonal probes along axes 1..8 (positions 13..20, beyond naive `.take(8)`!).
        let mut cands = Vec::new();
        let mut k_piv = [0.0_f64; 9];
        k_piv[0] = 1.0;
        cands.push(LeverageAttentionCandidate {
            key: k_piv,
            salience: 0.4,
            base_weight: 2.0,
            pinned: true,
            is_muted_default: false,
            is_reference_pivot: true,
            tie_id: (0, 0),
        });
        for i in 0..12_u16 {
            let mut k = [0.0_f64; 9];
            k[0] = 1.0;
            k[1] = 1.0 + 1.0e-3 * f64::from(i);
            cands.push(LeverageAttentionCandidate {
                key: k,
                salience: 0.5,
                base_weight: 1.0,
                pinned: false,
                is_muted_default: false,
                is_reference_pivot: false,
                tie_id: (i + 1, 0),
            });
        }
        for axis in 2..9 {
            let mut k = [0.0_f64; 9];
            k[0] = 1.0;
            k[axis] = 1.0;
            cands.push(LeverageAttentionCandidate {
                key: k,
                salience: 0.3,
                base_weight: 1.0,
                pinned: false,
                is_muted_default: false,
                is_reference_pivot: false,
                tie_id: (100 + axis as u16, 0),
            });
        }

        let sel_fwd = select_z_head_leverage_observations(
            &cands,
            9,
            MAX_MODULATED_OBSERVATIONS,
            1.0e-2,
            1.0e-2,
            0.5,
        );
        assert_eq!(sel_fwd.len(), MAX_MODULATED_OBSERVATIONS);
        // All 7 trailing orthogonal probes MUST be selected!
        for axis in 2..9 {
            let expected_tie = (100 + axis as u16, 0);
            assert!(
                sel_fwd
                    .iter()
                    .any(|&(idx, _)| cands[idx].tie_id == expected_tie),
                "trailing orthogonal probe axis={axis} was dropped!"
            );
        }

        // Reversed registry order must pick the EXACT same tie_ids with 0-ULP identical weights!
        let mut rev = cands.clone();
        rev.reverse();
        let sel_rev = select_z_head_leverage_observations(
            &rev,
            9,
            MAX_MODULATED_OBSERVATIONS,
            1.0e-2,
            1.0e-2,
            0.5,
        );
        assert_eq!(sel_fwd.len(), sel_rev.len());
        for (&(i_f, w_f), &(i_r, w_r)) in sel_fwd.iter().zip(&sel_rev) {
            assert_eq!(cands[i_f].tie_id, rev[i_r].tie_id);
            assert_eq!(w_f.to_bits(), w_r.to_bits());
        }
    }

    proptest! {
        #[test]
        fn prop_leverage_selection_permutation_invariant_in_8d_and_9d(
            d_z in 8_usize..=9_usize,
            sal in prop::collection::vec(0.01_f64..3.0, 6..=12),
        ) {
            let mut cands = Vec::with_capacity(sal.len());
            for (i, &r) in sal.iter().enumerate() {
                let mut key = [0.0_f64; 9];
                if d_z == 9 {
                    key[0] = 1.0;
                    key[1 + (i % 8)] = 0.5 + 0.1 * (i as f64);
                } else {
                    key[i % 8] = 0.5 + 0.1 * (i as f64);
                }
                cands.push(LeverageAttentionCandidate {
                    key,
                    salience: r,
                    base_weight: if i == 0 { 2.0 } else { 1.0 },
                    pinned: i == 0,
                    is_muted_default: d_z == 8 && i == 0,
                    is_reference_pivot: d_z == 9 && i == 0,
                    tie_id: (i as u16, 0),
                });
            }
            let fwd = select_z_head_leverage_observations(&cands, d_z, 6, 1.0e-2, 1.0e-2, 0.5);
            let mut rev = cands.clone();
            rev.reverse();
            let bwd = select_z_head_leverage_observations(&rev, d_z, 6, 1.0e-2, 1.0e-2, 0.5);
            prop_assert_eq!(fwd.len(), bwd.len());
            for (&(ia, wa), &(ib, wb)) in fwd.iter().zip(&bwd) {
                prop_assert_eq!(cands[ia].tie_id, rev[ib].tie_id);
                prop_assert!((wa - wb).abs() <= 1.0e-12);
            }
        }
    }
}
