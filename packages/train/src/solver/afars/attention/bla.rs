//! Per-bin coherence-gated `1.5-Entmax` and frequency-continuous hemisphere-aligned
//! principal-phasor `BLA` spectrum pooling (`ADR-0030`, `ref[train.pipeline.physics-probe]`,
//! `ref[train.pipeline.offline-attention]`).

use crate::linalg::entmax::entmax15_forward_into;
use crate::solver::vector_fit::{ErbSpectrum2048, NUM_ERB_VF_BINS, build_erb_frequency_grid};

/// Temperature $\tau_{\text{bla}} = 0.5$ for per-bin `1.5-Entmax` spectral salience pooling.
pub const BLA_ATTENTION_TAU: f64 = 0.5;
/// Minimum broadband linear coherence $\gamma_s \ge 0.05$ to participate in `BLA` pooling.
pub const BLA_MIN_ACTIVE_COHERENCE: f64 = 0.05;
/// Minimum wet RMS gain threshold (`-60 dB`) excluding muted stems from spectral pooling.
pub const BLA_MIN_ACTIVE_RMS_DB: f64 = -60.0;
/// Half-span (in ERB grid bins) used for local log-magnitude curvature $\kappa_{s,k}$.
pub const BLA_CURVATURE_HALF_SPAN: usize = 8;

const _: () = assert!(BLA_ATTENTION_TAU > 0.0 && BLA_ATTENTION_TAU <= 2.0);
const _: () = assert!(BLA_MIN_ACTIVE_COHERENCE > 0.0 && BLA_MIN_ACTIVE_COHERENCE < 0.5);
const _: () = assert!(BLA_MIN_ACTIVE_RMS_DB < -20.0 && BLA_MIN_ACTIVE_RMS_DB > -100.0);
const _: () = assert!(BLA_CURVATURE_HALF_SPAN >= 2 && BLA_CURVATURE_HALF_SPAN <= 32);

/// Borrowed per-stem spectral input for [`pool_simo_bla_entmax_phasor`].
#[derive(Clone, Copy, Debug)]
pub struct BlaStemInput<'a> {
    /// Deterministic stem identifier used for canonical tie-breaking and ordering invariance.
    pub stem_index: u16,
    /// Broadband dry-to-wet linear coherence $\gamma_s \in [0, 1]$.
    pub linear_coherence: f64,
    /// Wet RMS gain relative to dry in dB (muted stems `< -60 dB` are excluded).
    pub rms_gain_db: f64,
    /// `2048`-bin ERB Best Linear Approximation transfer spectrum.
    pub bla_spec: &'a ErbSpectrum2048,
}

#[inline]
fn median_f64_scratch(vals: &[f64], scratch: &mut Vec<f64>) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    scratch.clear();
    scratch.extend_from_slice(vals);
    scratch.sort_by(f64::total_cmp);
    let mid = scratch.len() / 2;
    if scratch.len().is_multiple_of(2) {
        0.5 * (scratch[mid - 1] + scratch[mid])
    } else {
        scratch[mid]
    }
}

#[inline]
fn unit_phasor(h: [f64; 2]) -> Option<[f64; 2]> {
    let mag = (h[0] * h[0] + h[1] * h[1]).sqrt();
    if mag.is_finite() && mag > 1.0e-12 {
        Some([h[0] / mag, h[1] / mag])
    } else {
        None
    }
}

#[derive(Clone, Copy, Default)]
struct ChannelHemisphereTracker {
    prev_star: Option<usize>,
    prev_sign: f64,
    prev_phasor: Option<[f64; 2]>,
}

impl ChannelHemisphereTracker {
    #[inline]
    fn new() -> Self {
        Self {
            prev_star: None,
            prev_sign: 1.0,
            prev_phasor: None,
        }
    }

    #[inline]
    fn pool_bin(
        &mut self,
        active: &[&BlaStemInput<'_>],
        probs: &[f64],
        star_pos: usize,
        bin_k: usize,
        is_right: bool,
    ) -> [f64; 2] {
        let get_h = |s_idx: usize| -> [f64; 2] {
            let spec = active[s_idx].bla_spec;
            let slice = if is_right { &spec.h_r } else { &spec.h_l };
            let raw = slice.get(bin_k).copied().unwrap_or([1.0, 0.0]);
            if raw[0].is_finite() && raw[1].is_finite() {
                raw
            } else {
                [0.0, 0.0]
            }
        };

        let mut u_raw = unit_phasor(get_h(star_pos));
        if u_raw.is_none() {
            for (pos, &p) in probs.iter().enumerate() {
                if p > 0.0
                    && let Some(u) = unit_phasor(get_h(pos))
                {
                    u_raw = Some(u);
                    break;
                }
            }
        }
        let u_raw = u_raw.unwrap_or([1.0, 0.0]);

        // 1-bin frequency-continuous hemisphere orientation: preserve orientation across
        // consecutive bins owned by the same dominant stem (preserving genuine high-frequency
        // delay wraps), and align hemisphere sign on soft argmax-stem handoffs (`k -> k+1`)
        // so swapping to an opposite-polarity stem never injects a `180 deg` phase flip.
        let cur_sign = if self.prev_star == Some(star_pos) {
            self.prev_sign
        } else if let Some(prev) = self.prev_phasor {
            let dot = u_raw[0] * prev[0] + u_raw[1] * prev[1];
            if dot < 0.0 { -1.0 } else { 1.0 }
        } else {
            1.0
        };
        let u_ref = [cur_sign * u_raw[0], cur_sign * u_raw[1]];

        let mut log_mag = 0.0_f64;
        let mut p_re = 0.0_f64;
        let mut p_im = 0.0_f64;
        for (pos, &alpha) in probs.iter().enumerate() {
            if alpha <= 0.0 {
                continue;
            }
            let h = get_h(pos);
            let mag = (h[0] * h[0] + h[1] * h[1]).sqrt();
            log_mag += alpha * mag.max(1.0e-6).ln();
            if mag > 1.0e-12 {
                let ux = h[0] / mag;
                let uy = h[1] / mag;
                let sigma = if u_ref[0] * ux + u_ref[1] * uy >= 0.0 {
                    1.0
                } else {
                    -1.0
                };
                p_re += alpha * sigma * ux;
                p_im += alpha * sigma * uy;
            }
        }

        let bar_m = log_mag.exp();
        let p_norm = (p_re * p_re + p_im * p_im).sqrt();
        let p_hat = if p_norm > 1.0e-12 {
            [p_re / p_norm, p_im / p_norm]
        } else {
            u_ref
        };
        self.prev_star = Some(star_pos);
        self.prev_sign = cur_sign;
        self.prev_phasor = Some(p_hat);
        [bar_m * p_hat[0], bar_m * p_hat[1]]
    }
}

/// Pools per-stem `2048`-bin ERB `BLA` spectra via per-bin coherence-gated gain-invariant
/// `1.5-Entmax` attention (`tau_bla = 0.5`) and frequency-continuous hemisphere-aligned
/// principal-phasor aggregation (`ADR-0030`, `ref[train.pipeline.offline-attention]`).
///
/// Guarantees:
/// - `S = 1`: exact `0-ULP` identity copy of the active stem's spectrum.
/// - Zero `180 deg` destructive cancellation (`+2j` vs `-2j` yields `|H_bar| == 2.0`).
/// - Frequency-continuous hemisphere orientation across dominant-stem handoffs (`k -> k+1`).
/// - Complete invariance to input slice permutation.
#[must_use]
pub fn pool_simo_bla_entmax_phasor(
    stems: &[BlaStemInput<'_>],
    sample_rate_hz: f64,
) -> ErbSpectrum2048 {
    let mut active: Vec<&BlaStemInput<'_>> = stems
        .iter()
        .filter(|s| {
            s.rms_gain_db.is_finite()
                && s.rms_gain_db >= BLA_MIN_ACTIVE_RMS_DB
                && s.linear_coherence.is_finite()
                && s.linear_coherence >= BLA_MIN_ACTIVE_COHERENCE
                && !s.bla_spec.h_l.is_empty()
                && !s.bla_spec.h_r.is_empty()
        })
        .collect();

    if active.is_empty() {
        return ErbSpectrum2048 {
            sample_rate_hz,
            freqs_hz: build_erb_frequency_grid(sample_rate_hz, NUM_ERB_VF_BINS),
            h_l: vec![[1.0, 0.0]; NUM_ERB_VF_BINS],
            h_r: vec![[1.0, 0.0]; NUM_ERB_VF_BINS],
            weights: vec![1.0; NUM_ERB_VF_BINS],
            ir_l: Vec::new(),
            ir_r: Vec::new(),
        };
    }

    // Exact `0-ULP` identity when a single active stem is present (`S == 1`).
    if active.len() == 1 {
        let single = active[0].bla_spec;
        return ErbSpectrum2048 {
            sample_rate_hz,
            freqs_hz: if single.freqs_hz.len() == single.h_l.len() {
                single.freqs_hz.clone()
            } else {
                build_erb_frequency_grid(sample_rate_hz, single.h_l.len())
            },
            h_l: single.h_l.clone(),
            h_r: single.h_r.clone(),
            weights: single.weights.clone(),
            ir_l: single.ir_l.clone(),
            ir_r: single.ir_r.clone(),
        };
    }

    // Canonical stem_index ordering guarantees 0-ULP invariance to slice permutation.
    active.sort_by_key(|s| s.stem_index);
    let n_stems = active.len();
    let n_bins = active
        .iter()
        .map(|s| s.bla_spec.h_l.len().min(s.bla_spec.h_r.len()))
        .min()
        .unwrap_or(NUM_ERB_VF_BINS)
        .max(1);

    let freqs_hz = if active[0].bla_spec.freqs_hz.len() == n_bins {
        active[0].bla_spec.freqs_hz.clone()
    } else {
        build_erb_frequency_grid(sample_rate_hz, n_bins)
    };

    // Select highest-coherence impulse response (tie-breaking by lowest stem_index).
    let mut best_coh = -1.0_f64;
    let mut ir_l_best = Vec::new();
    let mut ir_r_best = Vec::new();
    for s in &active {
        if !s.bla_spec.ir_l.is_empty() && s.linear_coherence > best_coh {
            best_coh = s.linear_coherence;
            ir_l_best = s.bla_spec.ir_l.clone();
            ir_r_best = s.bla_spec.ir_r.clone();
        }
    }

    // Precompute per-stem stereo log-magnitude curves `L_{s,k}` and gain-invariant medians.
    let mut log_mag_table = vec![0.0_f64; n_stems * n_bins];
    let mut medians = vec![0.0_f64; n_stems];
    let mut med_scratch = Vec::with_capacity(n_bins);
    for (s_pos, stem) in active.iter().enumerate() {
        let row = &mut log_mag_table[s_pos * n_bins..(s_pos + 1) * n_bins];
        for (k, dst) in row.iter_mut().enumerate() {
            let hl = stem.bla_spec.h_l[k];
            let hr = stem.bla_spec.h_r[k];
            let pwr = hl[0] * hl[0] + hl[1] * hl[1] + hr[0] * hr[0] + hr[1] * hr[1];
            *dst = 0.5 * (if pwr.is_finite() { pwr } else { 0.0 } + 1.0e-12).ln();
        }
        medians[s_pos] = median_f64_scratch(row, &mut med_scratch);
    }

    let mut h_l = vec![[1.0_f64, 0.0]; n_bins];
    let mut h_r = vec![[1.0_f64, 0.0]; n_bins];
    let mut weights = vec![1.0_f64; n_bins];

    let mut scores = vec![0.0_f64; n_stems];
    let mut probs = vec![0.0_f64; n_stems];
    let mut q_buf = vec![0.0_f64; n_stems];
    let mut em_scratch = Vec::with_capacity(n_stems);
    let mut track_l = ChannelHemisphereTracker::new();
    let mut track_r = ChannelHemisphereTracker::new();

    for k in 0..n_bins {
        let k_lo = k.saturating_sub(BLA_CURVATURE_HALF_SPAN);
        let k_hi = (k + BLA_CURVATURE_HALF_SPAN).min(n_bins - 1);
        for (s_pos, stem) in active.iter().enumerate() {
            let row = &log_mag_table[s_pos * n_bins..(s_pos + 1) * n_bins];
            let l_sk = row[k];
            let excess = (l_sk - medians[s_pos]).max(0.0);
            let curv = (2.0 * l_sk - row[k_lo] - row[k_hi]).abs();
            let gamma = stem.linear_coherence.clamp(BLA_MIN_ACTIVE_COHERENCE, 1.0);
            let w_sk = stem
                .bla_spec
                .weights
                .get(k)
                .copied()
                .unwrap_or(1.0)
                .max(0.0);
            let prior = 0.5 * (gamma * w_sk).max(1.0e-6).ln();
            scores[s_pos] = (gamma * (0.6 * excess + 1.4 * curv) + prior) / BLA_ATTENTION_TAU;
        }
        if entmax15_forward_into(&scores, &mut probs, &mut q_buf, &mut em_scratch).is_err() {
            let inv = 1.0 / (n_stems as f64);
            probs.fill(inv);
        }

        // Tie-break dominant stem by lowest stem_index (canonical sort guarantees strict `>`).
        let mut star_pos = 0_usize;
        let mut best_p = probs[0];
        for (pos, &p) in probs.iter().enumerate().skip(1) {
            if p > best_p {
                best_p = p;
                star_pos = pos;
            }
        }

        h_l[k] = track_l.pool_bin(&active, &probs, star_pos, k, false);
        h_r[k] = track_r.pool_bin(&active, &probs, star_pos, k, true);

        let mut w_att = 0.0_f64;
        for (pos, &alpha) in probs.iter().enumerate() {
            if alpha > 0.0 {
                let gamma = active[pos]
                    .linear_coherence
                    .clamp(BLA_MIN_ACTIVE_COHERENCE, 1.0);
                let w_sk = active[pos]
                    .bla_spec
                    .weights
                    .get(k)
                    .copied()
                    .unwrap_or(1.0)
                    .max(0.0);
                w_att += alpha * gamma * w_sk;
            }
        }
        weights[k] = w_att.clamp(0.1, 4.0);
    }

    ErbSpectrum2048 {
        sample_rate_hz,
        freqs_hz,
        h_l,
        h_r,
        weights,
        ir_l: ir_l_best,
        ir_r: ir_r_best,
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    fn mk_spec(n_bins: usize, hl: Vec<[f64; 2]>, hr: Vec<[f64; 2]>) -> ErbSpectrum2048 {
        ErbSpectrum2048 {
            sample_rate_hz: 48_000.0,
            freqs_hz: build_erb_frequency_grid(48_000.0, n_bins),
            h_l: hl,
            h_r: hr,
            weights: vec![1.0; n_bins],
            ir_l: vec![1.0],
            ir_r: vec![1.0],
        }
    }

    #[test]
    fn test_bla_pooling_s1_0ulp_identity_and_180deg_anti_cancellation_with_handoff_continuity() {
        let n_bins = 64;
        // 1. S == 1 exact 0-ULP identity (including muted/incoherent neighbors filtered out).
        let hl_1: Vec<[f64; 2]> = (0..n_bins)
            .map(|k| {
                let a = (k as f64) * 0.21;
                [0.73 * a.cos(), -1.19 * a.sin()]
            })
            .collect();
        let hr_1: Vec<[f64; 2]> = (0..n_bins)
            .map(|k| {
                let a = (k as f64) * 0.17 + 0.5;
                [-0.41 * a.sin(), 0.89 * a.cos()]
            })
            .collect();
        let sp_1 = mk_spec(n_bins, hl_1.clone(), hr_1.clone());
        let sp_mute = mk_spec(n_bins, vec![[0.0, 0.0]; n_bins], vec![[0.0, 0.0]; n_bins]);
        let res_1 = pool_simo_bla_entmax_phasor(
            &[
                BlaStemInput {
                    stem_index: 0,
                    linear_coherence: 0.95,
                    rms_gain_db: 0.0,
                    bla_spec: &sp_1,
                },
                BlaStemInput {
                    stem_index: 1,
                    linear_coherence: 0.99,
                    rms_gain_db: -80.0,
                    bla_spec: &sp_mute,
                },
            ],
            48_000.0,
        );
        for k in 0..n_bins {
            assert_eq!(res_1.h_l[k][0].to_bits(), hl_1[k][0].to_bits());
            assert_eq!(res_1.h_l[k][1].to_bits(), hl_1[k][1].to_bits());
            assert_eq!(res_1.h_r[k][0].to_bits(), hr_1[k][0].to_bits());
            assert_eq!(res_1.h_r[k][1].to_bits(), hr_1[k][1].to_bits());
        }

        // 2. Opposite-polarity `+2j` vs `-2j` with soft argmax-stem handoffs across k -> k+1:
        //    magnitude must remain 2.0 (zero cancellation) and adjacent bins must NEVER flip 180 deg!
        let mut hl_pos = vec![[0.0, 2.0]; n_bins];
        let mut hl_neg = vec![[0.0, -2.0]; n_bins];
        for k in 0..n_bins {
            // Alternate which stem has a slight local salience bump so dominant stem swaps repeatedly.
            let bump: f64 = if (k / 8) % 2 == 0 { 1.0 } else { -1.0 };
            hl_pos[k] = [0.0, 2.0 + 0.05 * bump.max(0.0)];
            hl_neg[k] = [0.0, -(2.0 + 0.05 * (-bump).max(0.0))];
        }
        let sp_pos = mk_spec(n_bins, hl_pos, vec![[0.0, 2.0]; n_bins]);
        let sp_neg = mk_spec(n_bins, hl_neg, vec![[0.0, -2.0]; n_bins]);
        let pooled = pool_simo_bla_entmax_phasor(
            &[
                BlaStemInput {
                    stem_index: 0,
                    linear_coherence: 0.95,
                    rms_gain_db: 0.0,
                    bla_spec: &sp_pos,
                },
                BlaStemInput {
                    stem_index: 1,
                    linear_coherence: 0.95,
                    rms_gain_db: 0.0,
                    bla_spec: &sp_neg,
                },
            ],
            48_000.0,
        );
        for k in 0..n_bins {
            let mag_l = (pooled.h_l[k][0].powi(2) + pooled.h_l[k][1].powi(2)).sqrt();
            let mag_r = (pooled.h_r[k][0].powi(2) + pooled.h_r[k][1].powi(2)).sqrt();
            assert!((mag_l - 2.0).abs() <= 0.06, "bin {k}: mag_l={mag_l}");
            assert!((mag_r - 2.0).abs() < 1.0e-12, "bin {k}: mag_r={mag_r}");
            if k > 0 {
                let dot_l = pooled.h_l[k][0] * pooled.h_l[k - 1][0]
                    + pooled.h_l[k][1] * pooled.h_l[k - 1][1];
                assert!(
                    dot_l > 0.0,
                    "artificial 180-deg flip detected across k={} -> {k}: prev={:?} cur={:?}",
                    k - 1,
                    pooled.h_l[k - 1],
                    pooled.h_l[k]
                );
            }
        }

        // 3. Empty / all-incoherent fallback emits unity passthrough.
        let empty = pool_simo_bla_entmax_phasor(&[], 48_000.0);
        assert_eq!(empty.h_l.len(), NUM_ERB_VF_BINS);
        assert_eq!(empty.h_l[0], [1.0, 0.0]);
    }

    #[test]
    fn test_bla_pooling_gain_invariant_resonance_and_identical_spectrum_invariance() {
        let n_bins = 64;
        // Stem 0: +18 dB loud flat response (8.0). Stem 1: quieter 0 dB with +12 dB resonant peak at bin 32.
        let sp_loud_flat = mk_spec(n_bins, vec![[8.0, 0.0]; n_bins], vec![[8.0, 0.0]; n_bins]);
        let mut h_res = vec![[1.0, 0.0]; n_bins];
        for (k, slot) in h_res.iter_mut().enumerate() {
            let d = (k as f64) - 32.0;
            let gain = 1.0 + 3.0 * (-0.5 * (d / 2.5).powi(2)).exp();
            *slot = [gain, 0.0];
        }
        let sp_res = mk_spec(n_bins, h_res.clone(), h_res.clone());
        let pooled = pool_simo_bla_entmax_phasor(
            &[
                BlaStemInput {
                    stem_index: 0,
                    linear_coherence: 0.95,
                    rms_gain_db: 18.0,
                    bla_spec: &sp_loud_flat,
                },
                BlaStemInput {
                    stem_index: 1,
                    linear_coherence: 0.95,
                    rms_gain_db: 0.0,
                    bla_spec: &sp_res,
                },
            ],
            48_000.0,
        );
        // At bin 32, resonant stem wins sparse 1.5-Entmax over loud flat stem (exact 0 weight on loud stem!).
        let mag_peak = (pooled.h_l[32][0].powi(2) + pooled.h_l[32][1].powi(2)).sqrt();
        assert!(
            (mag_peak - 4.0).abs() < 0.05,
            "quiet resonant peak must not be drowned out by +18 dB flat stem: got {mag_peak}"
        );

        // Identical spectra across 3 stems -> exact reproduction to < 1e-14.
        let id = pool_simo_bla_entmax_phasor(
            &[
                BlaStemInput {
                    stem_index: 2,
                    linear_coherence: 0.9,
                    rms_gain_db: 0.0,
                    bla_spec: &sp_res,
                },
                BlaStemInput {
                    stem_index: 0,
                    linear_coherence: 0.9,
                    rms_gain_db: 0.0,
                    bla_spec: &sp_res,
                },
                BlaStemInput {
                    stem_index: 1,
                    linear_coherence: 0.9,
                    rms_gain_db: 0.0,
                    bla_spec: &sp_res,
                },
            ],
            48_000.0,
        );
        for k in 0..n_bins {
            assert!((id.h_l[k][0] - h_res[k][0]).abs() < 1.0e-14);
            assert!((id.h_l[k][1] - h_res[k][1]).abs() < 1.0e-14);
        }
    }

    proptest! {
        #[test]
        fn prop_bla_pooling_permutation_invariant_and_anti_cancelling(
            mag in 0.2_f64..5.0,
            phi in -core::f64::consts::PI..core::f64::consts::PI,
            coh0 in 0.2_f64..1.0,
            coh1 in 0.2_f64..1.0,
        ) {
            let n_bins = 32;
            let h_pos = [mag * phi.cos(), mag * phi.sin()];
            let h_neg = [-h_pos[0], -h_pos[1]];
            let s0 = mk_spec(n_bins, vec![h_pos; n_bins], vec![h_pos; n_bins]);
            let s1 = mk_spec(n_bins, vec![h_neg; n_bins], vec![h_neg; n_bins]);
            let a = BlaStemInput {
                stem_index: 10,
                linear_coherence: coh0,
                rms_gain_db: 0.0,
                bla_spec: &s0,
            };
            let b = BlaStemInput {
                stem_index: 20,
                linear_coherence: coh1,
                rms_gain_db: 0.0,
                bla_spec: &s1,
            };
            let p_ab = pool_simo_bla_entmax_phasor(&[a, b], 48_000.0);
            let p_ba = pool_simo_bla_entmax_phasor(&[b, a], 48_000.0);
            for k in 0..n_bins {
                prop_assert_eq!(p_ab.h_l[k][0].to_bits(), p_ba.h_l[k][0].to_bits());
                prop_assert_eq!(p_ab.h_l[k][1].to_bits(), p_ba.h_l[k][1].to_bits());
                let m = (p_ab.h_l[k][0].powi(2) + p_ab.h_l[k][1].powi(2)).sqrt();
                prop_assert!((m - mag).abs() <= 1.0e-11);
            }
        }
    }
}
