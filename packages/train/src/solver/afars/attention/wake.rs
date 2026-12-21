//! Salience-gated `1.5-Entmax` octave-space `Quad-LFO` / `Pooled P` carrier rate pooling and
//! multi-cluster `Op-T` transport delay wake attention (`ADR-0030`,
//! `ref[train.pipeline.physics-probe]`, `ref[train.pipeline.offline-attention]`).

use crate::linalg::entmax::entmax15_forward_into;

/// Temperature $\tau_{\text{lfo}} = 0.15$ for salience-gated `1.5-Entmax` LFO wake pooling.
pub const LFO_WAKE_ATTENTION_TAU: f64 = 0.15;
/// Minimum active LFO rate (Hz) included in octave-space pooling.
pub const LFO_WAKE_MIN_RATE_HZ: f64 = 0.05;
/// Minimum modulation depth salience included in LFO wake pooling.
pub const LFO_WAKE_MIN_DEPTH: f64 = 0.01;

/// Minimum GCC-PHAT peak-to-noise ratio (`> 6.5`) included in delay cluster wake attention.
pub const DELAY_WAKE_MIN_STRENGTH: f64 = 6.5;
/// Temperature $\tau_{\text{dly}} = 2.0$ for `1.5-Entmax` transport delay clustering.
pub const DELAY_WAKE_TAU: f64 = 2.0;
/// Minimum `48 kHz` delay lag (`>= 8.0` samples) accepted into `Op-T` transport wake.
pub const DELAY_WAKE_MIN_SAMPLES_48K: f64 = 8.0;
/// Maximum `48 kHz` delay lag clamped on `Op-T` transport wake (`2.0 s` = `96,000` samples).
pub const DELAY_WAKE_MAX_SAMPLES_48K: f64 = 96_000.0;
/// Log-delay cluster merge tolerance (`0.07` octaves $\approx \pm 5\%$).
pub const DELAY_WAKE_CLUSTER_TOL_OCT: f64 = 0.07;
/// Maximum number of distinct delay clusters populated into `transport_quads[0].delay_samples[0..4]`.
pub const DELAY_WAKE_MAX_CLUSTERS: usize = 4;

const SINGLE_CLUSTER_DETUNE: [f64; 4] = [1.0, 1.007, 0.993, 1.013];

const _: () = assert!(LFO_WAKE_ATTENTION_TAU > 0.0 && LFO_WAKE_ATTENTION_TAU <= 1.0);
const _: () = assert!(LFO_WAKE_MIN_RATE_HZ > 0.0 && LFO_WAKE_MIN_DEPTH > 0.0);
const _: () = assert!(DELAY_WAKE_MIN_STRENGTH > 1.0 && DELAY_WAKE_TAU > 0.0);
const _: () = assert!(DELAY_WAKE_CLUSTER_TOL_OCT > 0.01 && DELAY_WAKE_CLUSTER_TOL_OCT < 0.25);
const _: () = assert!(DELAY_WAKE_MAX_CLUSTERS == 4);

/// One active stem or sweep modulation observation feeding [`pool_lfo_wake_attention`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LfoWakeObservation {
    /// Detected modulation rate in Hz (`> 0.05` active).
    pub rate_hz: f64,
    /// Modulation depth salience in `(0.01, 1.0]`.
    pub depth_score: f64,
    /// Quantized `LOG_INERTIA_ALPHA_3K_LUT` spin-up inertia index (`0..=255`).
    pub alpha_up_q8: u8,
    /// Quantized `LOG_INERTIA_ALPHA_3K_LUT` coast-down inertia index (`0..=255`).
    pub alpha_dn_q8: u8,
}

/// Octave-space `1.5-Entmax` pooled LFO carrier frequency and quantized inertia indices.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LfoWakePooled {
    /// Attention-pooled LFO frequency in Hz (`2^(sum alpha_m log2(f_m))`).
    pub rate_hz: f64,
    /// Attention-pooled quantized spin-up inertia index.
    pub alpha_up_q8: u8,
    /// Attention-pooled quantized coast-down inertia index.
    pub alpha_dn_q8: u8,
}

/// Pools active LFO / `Pooled P` carrier observations in octave space under salience-gated
/// `1.5-Entmax` (`tau_lfo = 0.15`), eliminating slice-order bias and suppressing weak jitter
/// observations to exact `0.0` weight (`ref[train.pipeline.offline-attention]`).
#[must_use]
pub fn pool_lfo_wake_attention(obs: &[LfoWakeObservation]) -> Option<LfoWakePooled> {
    let mut active: Vec<LfoWakeObservation> = obs
        .iter()
        .copied()
        .filter(|o| {
            o.rate_hz.is_finite()
                && o.rate_hz > LFO_WAKE_MIN_RATE_HZ
                && o.depth_score.is_finite()
                && o.depth_score > LFO_WAKE_MIN_DEPTH
        })
        .collect();
    if active.is_empty() {
        return None;
    }

    // Canonical sort guarantees 0-ULP permutation invariance across arbitrary stem orders.
    active.sort_by(|a, b| {
        b.depth_score
            .total_cmp(&a.depth_score)
            .then_with(|| a.rate_hz.total_cmp(&b.rate_hz))
            .then_with(|| a.alpha_up_q8.cmp(&b.alpha_up_q8))
            .then_with(|| a.alpha_dn_q8.cmp(&b.alpha_dn_q8))
    });

    if active.len() == 1 {
        let o = active[0];
        return Some(LfoWakePooled {
            rate_hz: o.rate_hz,
            alpha_up_q8: o.alpha_up_q8,
            alpha_dn_q8: o.alpha_dn_q8,
        });
    }

    let m = active.len();
    let scores: Vec<f64> = active
        .iter()
        .map(|o| o.depth_score / LFO_WAKE_ATTENTION_TAU)
        .collect();
    let mut probs = vec![0.0_f64; m];
    let mut q_buf = vec![0.0_f64; m];
    let mut scratch = Vec::with_capacity(m);
    if entmax15_forward_into(&scores, &mut probs, &mut q_buf, &mut scratch).is_err() {
        probs.fill(1.0 / (m as f64));
    }

    let mut log2_rate = 0.0_f64;
    let mut q_up_acc = 0.0_f64;
    let mut q_dn_acc = 0.0_f64;
    for (o, &alpha) in active.iter().zip(&probs) {
        if alpha > 0.0 {
            log2_rate += alpha * o.rate_hz.log2();
            q_up_acc += alpha * f64::from(o.alpha_up_q8);
            q_dn_acc += alpha * f64::from(o.alpha_dn_q8);
        }
    }
    Some(LfoWakePooled {
        rate_hz: log2_rate.exp2(),
        alpha_up_q8: q_up_acc.round().clamp(0.0, 255.0) as u8,
        alpha_dn_q8: q_dn_acc.round().clamp(0.0, 255.0) as u8,
    })
}

/// One active `Op-T` transport delay observation feeding [`pool_delay_clusters_attention`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DelayWakeObservation {
    /// Dominant non-zero GCC-PHAT peak delay in `48 kHz` samples (`>= 8.0` active).
    pub delay_samples_48k: f64,
    /// GCC-PHAT peak-to-noise ratio (`> 6.5` active).
    pub delay_strength: f64,
}

/// Multi-cluster `1.5-Entmax` attended delay wake result for `transport_quads[0].delay_samples`.
#[derive(Clone, Debug, PartialEq)]
pub struct DelayClusterWake {
    /// Top `1..=4` attended cluster log-mean delays in `48 kHz` samples, sorted descending by mass.
    pub cluster_delays_48k: Vec<f64>,
    /// Accumulated `1.5-Entmax` attention mass per cluster (aligned with `cluster_delays_48k`).
    pub cluster_masses: Vec<f64>,
    /// Ready-to-install `4`-lane `Op-T` delay line lengths (`48 kHz` samples).
    pub quad_delays_48k: [f64; DELAY_WAKE_MAX_CLUSTERS],
}

/// Clusters active `Op-T` delay observations within `±5%` (`0.07` octaves) under `1.5-Entmax`
/// salience weights `((delay_strength - 6.5) / 2.0)` and populates `1..=4` delay lines
/// deterministically independent of stem order (`ref[train.pipeline.offline-attention]`).
#[must_use]
pub fn pool_delay_clusters_attention(obs: &[DelayWakeObservation]) -> Option<DelayClusterWake> {
    let mut active: Vec<DelayWakeObservation> = obs
        .iter()
        .copied()
        .filter(|o| {
            o.delay_strength.is_finite()
                && o.delay_strength > DELAY_WAKE_MIN_STRENGTH
                && o.delay_samples_48k.is_finite()
                && o.delay_samples_48k >= DELAY_WAKE_MIN_SAMPLES_48K
        })
        .collect();
    if active.is_empty() {
        return None;
    }

    // Canonical sort descending by strength (tie-break ascending by delay) for permutation invariance.
    active.sort_by(|a, b| {
        b.delay_strength
            .total_cmp(&a.delay_strength)
            .then_with(|| a.delay_samples_48k.total_cmp(&b.delay_samples_48k))
    });

    let m = active.len();
    let scores: Vec<f64> = active
        .iter()
        .map(|o| (o.delay_strength - DELAY_WAKE_MIN_STRENGTH) / DELAY_WAKE_TAU)
        .collect();
    let mut probs = vec![0.0_f64; m];
    let mut q_buf = vec![0.0_f64; m];
    let mut scratch = Vec::with_capacity(m);
    if entmax15_forward_into(&scores, &mut probs, &mut q_buf, &mut scratch).is_err() {
        probs.fill(1.0 / (m as f64));
    }

    // Greedy log-delay clustering within `±0.07` octaves (~±5%) over strictly attended observations.
    struct ClusterAcc {
        mass: f64,
        weighted_log2: f64,
        count: usize,
        first_delay: f64,
    }
    let mut clusters: Vec<ClusterAcc> = Vec::new();
    for (o, &alpha) in active.iter().zip(&probs) {
        if alpha <= 0.0 {
            continue;
        }
        let d_clamped = o
            .delay_samples_48k
            .clamp(DELAY_WAKE_MIN_SAMPLES_48K, DELAY_WAKE_MAX_SAMPLES_48K);
        let log2_d = d_clamped.log2();
        let mut best_c: Option<(usize, f64)> = None;
        for (c_idx, cl) in clusters.iter().enumerate() {
            let center = cl.weighted_log2 / cl.mass;
            let dist = (log2_d - center).abs();
            if dist <= DELAY_WAKE_CLUSTER_TOL_OCT
                && best_c.is_none_or(|(_, bd)| dist < bd - 1.0e-12)
            {
                best_c = Some((c_idx, dist));
            }
        }
        if let Some((c_idx, _)) = best_c {
            clusters[c_idx].mass += alpha;
            clusters[c_idx].weighted_log2 += alpha * log2_d;
            clusters[c_idx].count += 1;
        } else {
            clusters.push(ClusterAcc {
                mass: alpha,
                weighted_log2: alpha * log2_d,
                count: 1,
                first_delay: d_clamped,
            });
        }
    }
    if clusters.is_empty() {
        return None;
    }

    let mut ranked: Vec<(f64, f64)> = clusters
        .into_iter()
        .map(|c| {
            let d = if c.count == 1 {
                c.first_delay
            } else {
                (c.weighted_log2 / c.mass)
                    .exp2()
                    .clamp(DELAY_WAKE_MIN_SAMPLES_48K, DELAY_WAKE_MAX_SAMPLES_48K)
            };
            (c.mass, d)
        })
        .collect();
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.total_cmp(&b.1)));
    ranked.truncate(DELAY_WAKE_MAX_CLUSTERS);

    let cluster_masses: Vec<f64> = ranked.iter().map(|&(mass, _)| mass).collect();
    let cluster_delays_48k: Vec<f64> = ranked.iter().map(|&(_, d)| d).collect();
    let clamp_d = |d: f64| d.clamp(DELAY_WAKE_MIN_SAMPLES_48K, DELAY_WAKE_MAX_SAMPLES_48K);

    let quad_delays_48k = match cluster_delays_48k.len() {
        1 => {
            let d0 = cluster_delays_48k[0];
            [
                clamp_d(d0 * SINGLE_CLUSTER_DETUNE[0]),
                clamp_d(d0 * SINGLE_CLUSTER_DETUNE[1]),
                clamp_d(d0 * SINGLE_CLUSTER_DETUNE[2]),
                clamp_d(d0 * SINGLE_CLUSTER_DETUNE[3]),
            ]
        }
        2 => {
            let (d0, d1) = (cluster_delays_48k[0], cluster_delays_48k[1]);
            [
                d0,
                d1,
                clamp_d(d0 * SINGLE_CLUSTER_DETUNE[1]),
                clamp_d(d1 * SINGLE_CLUSTER_DETUNE[2]),
            ]
        }
        3 => {
            let (d0, d1, d2) = (
                cluster_delays_48k[0],
                cluster_delays_48k[1],
                cluster_delays_48k[2],
            );
            [d0, d1, d2, clamp_d(d0 * SINGLE_CLUSTER_DETUNE[1])]
        }
        _ => [
            cluster_delays_48k[0],
            cluster_delays_48k[1],
            cluster_delays_48k[2],
            cluster_delays_48k[3],
        ],
    };

    Some(DelayClusterWake {
        cluster_delays_48k,
        cluster_masses,
        quad_delays_48k,
    })
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn test_lfo_wake_attention_suppresses_jitter_and_pools_in_octave_space() {
        // Weak noise jitter (depth 0.02 at 0.2 Hz) listed FIRST must receive exact 0.0 weight
        // alongside strong genuine LFO (depth 0.60 at 4.0 Hz).
        let obs = [
            LfoWakeObservation {
                rate_hz: 0.20,
                depth_score: 0.02,
                alpha_up_q8: 10,
                alpha_dn_q8: 10,
            },
            LfoWakeObservation {
                rate_hz: 4.00,
                depth_score: 0.60,
                alpha_up_q8: 180,
                alpha_dn_q8: 90,
            },
        ];
        let pooled = pool_lfo_wake_attention(&obs).expect("active LFO");
        assert!((pooled.rate_hz - 4.0).abs() < 1.0e-12);
        assert_eq!(pooled.alpha_up_q8, 180);
        assert_eq!(pooled.alpha_dn_q8, 90);

        // Two equal-salience observations at 1.0 Hz and 4.0 Hz pool to geometric mean 2.0 Hz!
        let eq = [
            LfoWakeObservation {
                rate_hz: 1.0,
                depth_score: 0.5,
                alpha_up_q8: 100,
                alpha_dn_q8: 200,
            },
            LfoWakeObservation {
                rate_hz: 4.0,
                depth_score: 0.5,
                alpha_up_q8: 200,
                alpha_dn_q8: 100,
            },
        ];
        let p_eq = pool_lfo_wake_attention(&eq).expect("equal LFOs");
        assert!((p_eq.rate_hz - 2.0).abs() < 1.0e-12);
        assert_eq!(p_eq.alpha_up_q8, 150);
        assert_eq!(p_eq.alpha_dn_q8, 150);
        assert!(pool_lfo_wake_attention(&[]).is_none());
    }

    #[test]
    fn test_delay_clusters_attention_merges_within_5pct_and_preserves_multi_cluster_modes() {
        // Single cluster with ±2% jitter collapses into 1 detuned quad.
        let single = pool_delay_clusters_attention(&[
            DelayWakeObservation {
                delay_samples_48k: 1_200.0,
                delay_strength: 12.0,
            },
            DelayWakeObservation {
                delay_samples_48k: 1_224.0,
                delay_strength: 11.8,
            },
        ])
        .expect("single cluster");
        assert_eq!(single.cluster_delays_48k.len(), 1);
        assert!((single.quad_delays_48k[1] / single.quad_delays_48k[0] - 1.007).abs() < 1.0e-6);

        // Slapback (50 ms = 2400) + echo (300 ms = 14400) stay 2 distinct clusters!
        let dual = pool_delay_clusters_attention(&[
            DelayWakeObservation {
                delay_samples_48k: 2_400.0,
                delay_strength: 11.5,
            },
            DelayWakeObservation {
                delay_samples_48k: 14_400.0,
                delay_strength: 12.0,
            },
        ])
        .expect("dual cluster");
        assert_eq!(dual.cluster_delays_48k.len(), 2);
        assert!((dual.quad_delays_48k[0] - 14_400.0).abs() < 1.0);
        assert!((dual.quad_delays_48k[1] - 2_400.0).abs() < 1.0);

        // 4 distinct clusters populate all 4 lanes.
        let quad = pool_delay_clusters_attention(&[
            DelayWakeObservation {
                delay_samples_48k: 600.0,
                delay_strength: 11.0,
            },
            DelayWakeObservation {
                delay_samples_48k: 2_400.0,
                delay_strength: 11.5,
            },
            DelayWakeObservation {
                delay_samples_48k: 9_600.0,
                delay_strength: 12.0,
            },
            DelayWakeObservation {
                delay_samples_48k: 24_000.0,
                delay_strength: 11.2,
            },
        ])
        .expect("4 clusters");
        assert_eq!(quad.cluster_delays_48k.len(), 4);
        assert!(quad.quad_delays_48k.contains(&600.0));
        assert!(quad.quad_delays_48k.contains(&24_000.0));
    }

    proptest! {
        #[test]
        fn prop_wake_attention_is_permutation_invariant(
            r0 in 0.1_f64..12.0,
            r1 in 0.1_f64..12.0,
            d0 in 0.05_f64..1.0,
            d1 in 0.05_f64..1.0,
            lag0 in 16.0_f64..48_000.0,
            lag1 in 16.0_f64..48_000.0,
            s0 in 7.0_f64..20.0,
            s1 in 7.0_f64..20.0,
        ) {
            let lo0 = LfoWakeObservation { rate_hz: r0, depth_score: d0, alpha_up_q8: 40, alpha_dn_q8: 120 };
            let lo1 = LfoWakeObservation { rate_hz: r1, depth_score: d1, alpha_up_q8: 200, alpha_dn_q8: 60 };
            let pa = pool_lfo_wake_attention(&[lo0, lo1]).unwrap();
            let pb = pool_lfo_wake_attention(&[lo1, lo0]).unwrap();
            prop_assert_eq!(pa.rate_hz.to_bits(), pb.rate_hz.to_bits());
            prop_assert_eq!(pa.alpha_up_q8, pb.alpha_up_q8);
            prop_assert_eq!(pa.alpha_dn_q8, pb.alpha_dn_q8);

            let do0 = DelayWakeObservation { delay_samples_48k: lag0, delay_strength: s0 };
            let do1 = DelayWakeObservation { delay_samples_48k: lag1, delay_strength: s1 };
            let da = pool_delay_clusters_attention(&[do0, do1]).unwrap();
            let db = pool_delay_clusters_attention(&[do1, do0]).unwrap();
            for i in 0..4 {
                prop_assert_eq!(da.quad_delays_48k[i].to_bits(), db.quad_delays_48k[i].to_bits());
            }
        }
    }
}
