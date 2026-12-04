//! `68-D` cross-stem difference descriptors `[36 ERB ΔS, 16 staircase ΔD, 16 env ΔE]`,
//! cosine similarity matrix `C_{s,s'}`, and control-name/order-invariant representative
//! stem selection (`K_rep = min(S - 1, 12)`).

use core::cmp::Ordering;

use crate::TrainError;
use crate::perceptual::erblet::{
    ErbletStereoOutputs, ErbletWorkspace, MinPhaseErbletBank, N_ERB_BANDS,
};

/// Number of ERB spectral difference dimensions (`ΔS`).
pub const CONTRASTIVE_ERB_DIMS: usize = N_ERB_BANDS;
/// Number of Regime-2 staircase level difference dimensions (`ΔD`).
pub const CONTRASTIVE_STAIRCASE_BINS: usize = 16;
/// Number of temporal envelope difference dimensions (`ΔE`).
pub const CONTRASTIVE_ENVELOPE_BINS: usize = 16;
/// Total cross-stem descriptor dimensionality (`36 + 16 + 16 = 68`).
pub const CONTRASTIVE_DESCRIPTOR_DIMS: usize =
    CONTRASTIVE_ERB_DIMS + CONTRASTIVE_STAIRCASE_BINS + CONTRASTIVE_ENVELOPE_BINS;
/// Maximum representative non-`StarCenter` stems selected for batched Phase 2B FiLM.
pub const CONTRASTIVE_MAX_REP_STEMS: usize = 12;

const _: () = assert!(CONTRASTIVE_ERB_DIMS == 36);
const _: () = assert!(CONTRASTIVE_STAIRCASE_BINS == 16);
const _: () = assert!(CONTRASTIVE_ENVELOPE_BINS == 16);
const _: () = assert!(CONTRASTIVE_DESCRIPTOR_DIMS == 68);
const _: () = assert!(CONTRASTIVE_MAX_REP_STEMS == 12);

const SCALE_CONSISTENT_REL_FLOOR: f64 = 1e-12;
const ABS_MIN_POWER_FLOOR: f64 = 1e-30;
const ENVELOPE_TAU_SEC: f64 = 0.015;
const DIVERSITY_NORM_DAMP_FRAC: f64 = 0.05;

/// `68-D` signed log-amplitude difference descriptor between a candidate off-center
/// stem and `StarCenter`: `[36 ERB ΔS, 16 staircase ΔD, 16 env ΔE]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StemDifferenceDescriptor {
    /// Raw descriptor entries in layout `[ΔS (0..36), ΔD (36..52), ΔE (52..68)]`.
    pub values: [f64; CONTRASTIVE_DESCRIPTOR_DIMS],
}

impl StemDifferenceDescriptor {
    /// Returns the `36-D` ERB log-spectrum difference slice `ΔS`.
    #[must_use]
    pub fn erb_delta(&self) -> &[f64] {
        &self.values[..CONTRASTIVE_ERB_DIMS]
    }

    /// Returns the `16-D` staircase temporal level difference slice `ΔD`.
    #[must_use]
    pub fn staircase_delta(&self) -> &[f64] {
        let start = CONTRASTIVE_ERB_DIMS;
        &self.values[start..start + CONTRASTIVE_STAIRCASE_BINS]
    }

    /// Returns the `16-D` leaky-envelope difference slice `ΔE`.
    #[must_use]
    pub fn envelope_delta(&self) -> &[f64] {
        let start = CONTRASTIVE_ERB_DIMS + CONTRASTIVE_STAIRCASE_BINS;
        &self.values[start..CONTRASTIVE_DESCRIPTOR_DIMS]
    }

    /// Euclidean (`L2`) norm of the full `68-D` descriptor vector.
    #[must_use]
    pub fn l2_norm(&self) -> f64 {
        self.values.iter().map(|v| v * v).sum::<f64>().sqrt()
    }
}

/// Computes `68-D` cross-stem difference descriptors `[36 ERB ΔS, 16 staircase ΔD, 16 env ΔE]`
/// comparing each candidate `(l, r)` stem against `StarCenter` `(star_l, star_r)`.
///
/// Exact properties:
/// - Identical audio (`cand == star`) produces exact `0.0` across all 68 dimensions.
/// - Scale-consistent: scaling both `star` and `cand` by any positive factor `alpha`
///   above the numerical noise floor preserves all 68 dimensions identically.
pub fn compute_cross_stem_descriptors(
    star_l: &[f64],
    star_r: &[f64],
    candidates: &[(&[f64], &[f64])],
    sample_rate_hz: f64,
    regime2_range: Option<(usize, usize)>,
) -> Result<Vec<StemDifferenceDescriptor>, TrainError> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(TrainError::NonFiniteInput {
            context: "compute_cross_stem_descriptors.sample_rate_hz",
        });
    }
    let n = star_l.len();
    if n == 0 || star_r.len() != n {
        return Err(TrainError::InvalidDimensions {
            context: "compute_cross_stem_descriptors.star_stereo",
            expected: n.max(1),
            actual: star_r.len(),
        });
    }
    for &(cl, cr) in candidates {
        if cl.len() != n {
            return Err(TrainError::InvalidDimensions {
                context: "compute_cross_stem_descriptors.candidate_l",
                expected: n,
                actual: cl.len(),
            });
        }
        if cr.len() != n {
            return Err(TrainError::InvalidDimensions {
                context: "compute_cross_stem_descriptors.candidate_r",
                expected: n,
                actual: cr.len(),
            });
        }
    }
    if candidates.is_empty() {
        return Ok(Vec::new());
    }

    let bank = MinPhaseErbletBank::new(n, sample_rate_hz)?;
    let mut ws = ErbletWorkspace::new(&bank);
    let mut star_erb = ErbletStereoOutputs::new(&bank);
    bank.forward_stereo(star_l, star_r, &mut ws, &mut star_erb)?;
    let star_band_pow = band_mean_powers(&bank, &star_erb);

    let stair_range = resolve_regime_range(n, regime2_range);
    let star_stair_pow = compute_binned_mean_power(
        &star_l[stair_range.0..stair_range.1],
        &star_r[stair_range.0..stair_range.1],
        CONTRASTIVE_STAIRCASE_BINS,
    );
    let env_decay = (-1.0 / (ENVELOPE_TAU_SEC * sample_rate_hz).max(1.0)).exp();
    let star_env_pow =
        compute_binned_envelope_power(star_l, star_r, env_decay, CONTRASTIVE_ENVELOPE_BINS);
    let star_mean_pow = stereo_mean_power(star_l, star_r);

    let mut cand_erb = ErbletStereoOutputs::new(&bank);
    let mut out = Vec::with_capacity(candidates.len());
    for &(cand_l, cand_r) in candidates {
        bank.forward_stereo(cand_l, cand_r, &mut ws, &mut cand_erb)?;
        let cand_band_pow = band_mean_powers(&bank, &cand_erb);
        let cand_stair_pow = compute_binned_mean_power(
            &cand_l[stair_range.0..stair_range.1],
            &cand_r[stair_range.0..stair_range.1],
            CONTRASTIVE_STAIRCASE_BINS,
        );
        let cand_env_pow =
            compute_binned_envelope_power(cand_l, cand_r, env_decay, CONTRASTIVE_ENVELOPE_BINS);
        let cand_mean_pow = stereo_mean_power(cand_l, cand_r);

        let ref_pow = star_mean_pow.max(cand_mean_pow);
        let erb_floor = (SCALE_CONSISTENT_REL_FLOOR * ref_pow).max(ABS_MIN_POWER_FLOOR);
        let time_floor = (SCALE_CONSISTENT_REL_FLOOR * ref_pow).max(ABS_MIN_POWER_FLOOR);

        let mut values = [0.0_f64; CONTRASTIVE_DESCRIPTOR_DIMS];
        for b in 0..CONTRASTIVE_ERB_DIMS {
            values[b] = signed_log_power_ratio(cand_band_pow[b], star_band_pow[b], erb_floor);
        }
        let stair_off = CONTRASTIVE_ERB_DIMS;
        for bin in 0..CONTRASTIVE_STAIRCASE_BINS {
            values[stair_off + bin] =
                signed_log_power_ratio(cand_stair_pow[bin], star_stair_pow[bin], time_floor);
        }
        let env_off = stair_off + CONTRASTIVE_STAIRCASE_BINS;
        for bin in 0..CONTRASTIVE_ENVELOPE_BINS {
            values[env_off + bin] =
                signed_log_power_ratio(cand_env_pow[bin], star_env_pow[bin], time_floor);
        }
        out.push(StemDifferenceDescriptor { values });
    }
    Ok(out)
}

/// Computes the symmetric pairwise cosine similarity matrix `C_{s,s'}` in `[-1, 1]`.
///
/// Zero-norm descriptors receive similarity `0.0` with all vectors (including self).
#[must_use]
pub fn compute_cosine_similarity_matrix(descriptors: &[StemDifferenceDescriptor]) -> Vec<Vec<f64>> {
    let m = descriptors.len();
    let norms: Vec<f64> = descriptors
        .iter()
        .map(StemDifferenceDescriptor::l2_norm)
        .collect();
    let mut sim = vec![vec![0.0_f64; m]; m];
    for i in 0..m {
        if norms[i] <= 0.0 || !norms[i].is_finite() {
            continue;
        }
        sim[i][i] = 1.0;
        for j in (i + 1)..m {
            if norms[j] <= 0.0 || !norms[j].is_finite() {
                continue;
            }
            let dot: f64 = descriptors[i]
                .values
                .iter()
                .zip(descriptors[j].values.iter())
                .map(|(a, b)| a * b)
                .sum();
            let c = (dot / (norms[i] * norms[j])).clamp(-1.0, 1.0);
            sim[i][j] = c;
            sim[j][i] = c;
        }
    }
    sim
}

/// Deterministically selects up to `K_rep = min(candidates.len(), max_rep, 12)`
/// maximally diverse representative stem indices purely from `68-D` descriptors and
/// pairwise cosine similarity `C_{s,s'}`.
///
/// Selection is invariant to control-name strings and input candidate permutation
/// (up to bit-identical descriptor ties).
#[must_use]
pub fn select_representative_stems(
    descriptors: &[StemDifferenceDescriptor],
    similarity: &[Vec<f64>],
    max_rep: usize,
) -> Vec<usize> {
    let m = descriptors.len();
    let k_rep = m.min(max_rep).min(CONTRASTIVE_MAX_REP_STEMS);
    if k_rep == 0 {
        return Vec::new();
    }

    let norms: Vec<f64> = descriptors
        .iter()
        .map(StemDifferenceDescriptor::l2_norm)
        .collect();
    let max_norm = norms.iter().copied().fold(0.0_f64, f64::max);

    // Canonical permutation-invariant ordering of candidates by (norm desc, descriptor lex desc).
    let mut canon_order: Vec<usize> = (0..m).collect();
    canon_order.sort_by(|&a, &b| {
        cmp_canonical_descriptor(&descriptors[a], norms[a], &descriptors[b], norms[b])
    });

    let mut selected = Vec::with_capacity(k_rep);
    let mut is_selected = vec![false; m];

    // Pick first representative with highest L2 descriptor energy (canonical tie-break).
    let first = canon_order[0];
    selected.push(first);
    is_selected[first] = true;

    let damp = DIVERSITY_NORM_DAMP_FRAC * max_norm;
    while selected.len() < k_rep {
        let mut best_idx = None;
        let mut best_score = f64::NEG_INFINITY;
        for &cand in &canon_order {
            if is_selected[cand] {
                continue;
            }
            let max_sim = selected
                .iter()
                .map(|&sel| similarity_entry(similarity, cand, sel))
                .fold(f64::NEG_INFINITY, f64::max);
            let angular_novelty = (1.0 - max_sim).clamp(0.0, 2.0);
            let energy_weight = if max_norm > 0.0 {
                norms[cand] / (norms[cand] + damp)
            } else {
                1.0
            };
            let score = angular_novelty * energy_weight;
            // Strict epsilon-free canonical tie-breaking: candidates are already in canon_order.
            if score > best_score + 1e-12 {
                best_score = score;
                best_idx = Some(cand);
            }
        }
        match best_idx {
            Some(idx) => {
                is_selected[idx] = true;
                selected.push(idx);
            }
            None => break,
        }
    }
    selected
}

fn cmp_canonical_descriptor(
    a: &StemDifferenceDescriptor,
    norm_a: f64,
    b: &StemDifferenceDescriptor,
    norm_b: f64,
) -> Ordering {
    // Quantize to 1e-10 precision so float summation noise across identical permutations is stable.
    let qa = (norm_a * 1e10).round();
    let qb = (norm_b * 1e10).round();
    match qb.total_cmp(&qa) {
        Ordering::Equal => {
            for (va, vb) in a.values.iter().zip(b.values.iter()) {
                let qva = (va * 1e10).round();
                let qvb = (vb * 1e10).round();
                let ord = qvb.total_cmp(&qva);
                if ord != Ordering::Equal {
                    return ord;
                }
            }
            Ordering::Equal
        }
        other => other,
    }
}

fn similarity_entry(similarity: &[Vec<f64>], i: usize, j: usize) -> f64 {
    similarity
        .get(i)
        .and_then(|row| row.get(j))
        .copied()
        .unwrap_or(0.0)
        .clamp(-1.0, 1.0)
}

fn signed_log_power_ratio(cand_pow: f64, star_pow: f64, floor: f64) -> f64 {
    if (cand_pow - star_pow).abs() == 0.0 {
        return 0.0;
    }
    0.5 * ((cand_pow + floor) / (star_pow + floor)).ln()
}

fn stereo_mean_power(left: &[f64], right: &[f64]) -> f64 {
    let n = left.len().max(1) as f64;
    let sum: f64 = left
        .iter()
        .zip(right.iter())
        .map(|(&l, &r)| 0.5 * (l * l + r * r))
        .sum();
    sum / n
}

fn band_mean_powers(
    bank: &MinPhaseErbletBank,
    out: &ErbletStereoOutputs,
) -> [f64; CONTRASTIVE_ERB_DIMS] {
    let mut powers = [0.0_f64; CONTRASTIVE_ERB_DIMS];
    for (b, slot) in powers.iter_mut().enumerate() {
        let m_phys = bank.bands[b].m_phys.max(1);
        let mut acc = 0.0_f64;
        for m in 0..m_phys {
            let lr = out.bands_l_re[b][m];
            let li = out.bands_l_im[b][m];
            let rr = out.bands_r_re[b][m];
            let ri = out.bands_r_im[b][m];
            acc += 0.5 * (lr * lr + li * li + rr * rr + ri * ri);
        }
        *slot = acc / (m_phys as f64);
    }
    powers
}

fn resolve_regime_range(total_len: usize, regime2_range: Option<(usize, usize)>) -> (usize, usize) {
    if let Some((start, end)) = regime2_range
        && start < end
        && end <= total_len
        && (end - start) >= CONTRASTIVE_STAIRCASE_BINS
    {
        return (start, end);
    }
    (0, total_len)
}

fn compute_binned_mean_power(left: &[f64], right: &[f64], bins: usize) -> Vec<f64> {
    let n = left.len();
    let mut out = vec![0.0_f64; bins];
    if n == 0 || bins == 0 {
        return out;
    }
    for (b, slot) in out.iter_mut().enumerate() {
        let start = (b * n) / bins;
        let end = (((b + 1) * n) / bins).max(start + 1).min(n);
        let count = (end - start).max(1) as f64;
        let mut sum = 0.0_f64;
        for i in start..end {
            let l = left[i];
            let r = right[i];
            sum += 0.5 * (l * l + r * r);
        }
        *slot = sum / count;
    }
    out
}

fn compute_binned_envelope_power(left: &[f64], right: &[f64], decay: f64, bins: usize) -> Vec<f64> {
    let n = left.len();
    let mut out = vec![0.0_f64; bins];
    if n == 0 || bins == 0 {
        return out;
    }
    let mut env = 0.0_f64;
    let mut accum = vec![0.0_f64; bins];
    let mut counts = vec![0_usize; bins];
    for i in 0..n {
        let p = 0.5 * (left[i] * left[i] + right[i] * right[i]);
        env = p.max(decay * env);
        let b = ((i * bins) / n).min(bins - 1);
        accum[b] += env;
        counts[b] += 1;
    }
    for b in 0..bins {
        out[b] = accum[b] / (counts[b].max(1) as f64);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_multitone(
        len: usize,
        sr: f64,
        lo_gain: f64,
        hi_gain: f64,
        env_gain: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let mut l = vec![0.0_f64; len];
        let mut r = vec![0.0_f64; len];
        for i in 0..len {
            let t = i as f64 / sr;
            let ramp = if i >= len / 2 { env_gain } else { 1.0 };
            let lo = lo_gain * (2.0 * std::f64::consts::PI * 120.0 * t).sin();
            let hi = hi_gain * (2.0 * std::f64::consts::PI * 4800.0 * t).sin();
            let s = ramp * (lo + hi);
            l[i] = s;
            r[i] = 0.9 * s;
        }
        (l, r)
    }

    #[test]
    fn test_cross_stem_descriptors_zero_at_identical_and_scale_consistent() {
        let sr = 48_000.0;
        let len = 4096;
        let (star_l, star_r) = synth_multitone(len, sr, 0.4, 0.25, 1.0);
        let (cand_l, cand_r) = synth_multitone(len, sr, 0.4, 0.75, 1.3);

        let descs = compute_cross_stem_descriptors(
            &star_l,
            &star_r,
            &[(&star_l, &star_r), (&cand_l, &cand_r)],
            sr,
            Some((1024, 3072)),
        )
        .expect("descriptors");
        assert_eq!(descs.len(), 2);
        assert!(
            descs[0].values.iter().all(|&v| v == 0.0),
            "identical audio must yield exact 0.0 descriptor"
        );
        assert!(descs[1].l2_norm() > 0.1);

        let alpha = 3.7;
        let star_l_s: Vec<f64> = star_l.iter().map(|v| v * alpha).collect();
        let star_r_s: Vec<f64> = star_r.iter().map(|v| v * alpha).collect();
        let cand_l_s: Vec<f64> = cand_l.iter().map(|v| v * alpha).collect();
        let cand_r_s: Vec<f64> = cand_r.iter().map(|v| v * alpha).collect();
        let descs_scaled = compute_cross_stem_descriptors(
            &star_l_s,
            &star_r_s,
            &[(&cand_l_s, &cand_r_s)],
            sr,
            Some((1024, 3072)),
        )
        .expect("scaled descriptors");

        let max_diff = descs[1]
            .values
            .iter()
            .zip(descs_scaled[0].values.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_diff < 1e-12, "scale invariance diff {max_diff}");
    }

    #[test]
    fn test_representative_selector_bounded_and_order_invariant() {
        let sr = 48_000.0;
        let len = 4096;
        let (star_l, star_r) = synth_multitone(len, sr, 0.3, 0.3, 1.0);
        let mut candidates = Vec::new();
        for i in 0..16 {
            let lo = 0.2 + 0.08 * (i % 5) as f64;
            let hi = 0.15 + 0.11 * ((i * 3) % 7) as f64;
            let env = 0.8 + 0.12 * ((i / 3) % 4) as f64;
            candidates.push(synth_multitone(len, sr, lo, hi, env));
        }
        let cand_refs: Vec<(&[f64], &[f64])> = candidates
            .iter()
            .map(|(l, r)| (l.as_slice(), r.as_slice()))
            .collect();
        let descs = compute_cross_stem_descriptors(&star_l, &star_r, &cand_refs, sr, None)
            .expect("descriptors");
        let sim = compute_cosine_similarity_matrix(&descs);
        for row in &sim {
            for &val in row {
                assert!((-1.0..=1.0).contains(&val), "cosine out of bounds: {val}");
            }
        }

        let sel = select_representative_stems(&descs, &sim, 12);
        assert_eq!(sel.len(), 12);
        let mut unique = sel.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), 12, "selected indices must be distinct");

        // Reversed permutation must pick the exact same multiset of descriptor vectors.
        let mut rev_indices: Vec<usize> = (0..candidates.len()).rev().collect();
        let rev_refs: Vec<(&[f64], &[f64])> = rev_indices
            .iter()
            .map(|&idx| (candidates[idx].0.as_slice(), candidates[idx].1.as_slice()))
            .collect();
        let rev_descs = compute_cross_stem_descriptors(&star_l, &star_r, &rev_refs, sr, None)
            .expect("rev descriptors");
        let rev_sim = compute_cosine_similarity_matrix(&rev_descs);
        let rev_sel = select_representative_stems(&rev_descs, &rev_sim, 12);
        let mapped_back: Vec<usize> = rev_sel.iter().map(|&j| rev_indices[j]).collect();
        assert_eq!(
            sel, mapped_back,
            "representative selection must be invariant to stem input order"
        );
        rev_indices.clear();
    }

    #[test]
    fn test_cross_stem_descriptors_errors_slices_and_degenerate_inputs() {
        let sr = 48_000.0;
        let len = 512_usize;
        let (star_l, star_r) = synth_multitone(len, sr, 0.3, 0.2, 1.0);
        let (cand_l, cand_r) = synth_multitone(len, sr, 0.5, 0.4, 1.2);

        assert!(matches!(
            compute_cross_stem_descriptors(&star_l, &star_r, &[], 0.0, None),
            Err(TrainError::NonFiniteInput { .. })
        ));
        assert!(matches!(
            compute_cross_stem_descriptors(&[], &[], &[], sr, None),
            Err(TrainError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            compute_cross_stem_descriptors(&star_l, &star_r[..len - 1], &[], sr, None),
            Err(TrainError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            compute_cross_stem_descriptors(
                &star_l,
                &star_r,
                &[(&cand_l[..len - 1], &cand_r)],
                sr,
                None,
            ),
            Err(TrainError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            compute_cross_stem_descriptors(
                &star_l,
                &star_r,
                &[(&cand_l, &cand_r[..len - 1])],
                sr,
                None,
            ),
            Err(TrainError::InvalidDimensions { .. })
        ));
        assert!(
            compute_cross_stem_descriptors(&star_l, &star_r, &[], sr, None)
                .unwrap()
                .is_empty()
        );

        // Invalid/short `regime2_range` falls back to `(0, len)` and slice accessors cover layout.
        let descs = compute_cross_stem_descriptors(
            &star_l,
            &star_r,
            &[(&star_l, &star_r), (&cand_l, &cand_r)],
            sr,
            Some((100, 105)),
        )
        .unwrap();
        assert_eq!(descs[1].erb_delta().len(), CONTRASTIVE_ERB_DIMS);
        assert_eq!(descs[1].staircase_delta().len(), CONTRASTIVE_STAIRCASE_BINS);
        assert_eq!(descs[1].envelope_delta().len(), CONTRASTIVE_ENVELOPE_BINS);

        let sim = compute_cosine_similarity_matrix(&descs);
        assert_eq!(sim[0][0], 0.0);
        assert_eq!(sim[0][1], 0.0);
        assert!((sim[1][1] - 1.0).abs() < 1.0e-12);

        // Zero-norm descriptor similarity & selection (`max_norm == 0.0` and `max_rep == 0`).
        let zero_descs = vec![descs[0], descs[0], descs[0]];
        let zero_sim = compute_cosine_similarity_matrix(&zero_descs);
        assert!(zero_sim.iter().flatten().all(|&v| v == 0.0));
        assert!(select_representative_stems(&zero_descs, &zero_sim, 0).is_empty());
        let sel_zero = select_representative_stems(&zero_descs, &[], 2);
        assert_eq!(sel_zero.len(), 2);
    }
}
