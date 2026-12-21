//! Sub-`20 us` exact 1-D Wasserstein CDF optimal-transport pole geodesic routing for V-fold
//! control sweeps (`ADR-0030`, `REQ-1.6`, `ref[train.pipeline.backbone-trajectory-opt]`).
//!
//! Computes the exact 1-D Monge quantile transport map $T_{k \to k+1}(\nu) = P_{k+1}^{-1}(P_k(\nu))$
//! over empirical log2-frequency spectral densities across adjacent V-fold sweep knots, separating
//! coherent pole frequency translations (routed directly into `StripLParam::Log2Fc` targets) from
//! stationary Q/bandwidth changes or scalar gain trims, and providing exact unimodal McCann
//! displacement-interpolation geodesics free of bimodal crossfade ghost peaks.

use super::invariants::WindowInvariants;

/// Minimum coherent log2-frequency pole shift (octaves) required to trigger `pole_translation`.
pub const WASSERSTEIN_MIN_SHIFT_OCT: f64 = 0.25;

/// Minimum directional + rigid-translation coherence in `[0, 1]` required to route a sweep into
/// `StripLParam::Log2Fc` rather than linear `w_ro_head` crossfades.
pub const WASSERSTEIN_MIN_COHERENCE: f64 = 0.65;

/// Minimum log2-frequency anchor (Hz) of the `16`-band `WindowInvariants` spectral grid.
const BAND16_F_MIN_HZ: f64 = 80.0;
/// Maximum log2-frequency anchor (Hz) of the `16`-band `WindowInvariants` spectral grid.
const BAND16_F_MAX_HZ: f64 = 14_000.0;

const _: () = {
    assert!(WASSERSTEIN_MIN_SHIFT_OCT > 0.05 && WASSERSTEIN_MIN_SHIFT_OCT < 1.0);
    assert!(WASSERSTEIN_MIN_COHERENCE > 0.3 && WASSERSTEIN_MIN_COHERENCE < 1.0);
};

/// Exact 1-D Wasserstein spectral transport summary between two log2-frequency spectra.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WassersteinTransport1D {
    /// Exact signed mean quantile displacement $\int_0^1 (Q_b(u) - Q_a(u))\,du$ (octaves).
    pub delta_log2_fc_oct: f64,
    /// Exact 1-D Wasserstein-1 distance $\int_0^1 |Q_b(u) - Q_a(u)|\,du$ (octaves).
    pub w1_distance_oct: f64,
    /// Exact 1-D Wasserstein-2 distance $\sqrt{\int_0^1 (Q_b(u) - Q_a(u))^2\,du}$ (octaves).
    pub w2_distance_oct: f64,
    /// Coherence in `[0, 1]` (`1.0` for rigid pole translation, `0.0` for symmetric Q widening).
    pub coherence: f64,
    /// `true` iff `|delta_log2_fc_oct| >= WASSERSTEIN_MIN_SHIFT_OCT` and
    /// `coherence >= WASSERSTEIN_MIN_COHERENCE`.
    pub is_coherent_pole_translation: bool,
}

fn normalize_density_and_cdf(weights: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
    let b = weights.len();
    if b == 0 {
        return None;
    }
    let mut sum = 0.0_f64;
    let mut p = vec![0.0_f64; b];
    for (dst, &w) in p.iter_mut().zip(weights) {
        let v = if w.is_finite() && w > 0.0 { w } else { 0.0 };
        *dst = v;
        sum += v;
    }
    if sum <= 1.0e-30 {
        return None;
    }
    let inv = 1.0 / sum;
    let mut cdf = vec![0.0_f64; b + 1];
    let mut acc = 0.0_f64;
    for i in 0..b {
        p[i] *= inv;
        acc += p[i];
        cdf[i + 1] = acc.min(1.0);
    }
    cdf[b] = 1.0;
    Some((p, cdf))
}

#[inline]
fn eval_quantile_on_bin(nu_edges: &[f64], cdf: &[f64], p: &[f64], bin: usize, u: f64) -> f64 {
    let w = p[bin];
    if w <= 1.0e-30 {
        0.5 * (nu_edges[bin] + nu_edges[bin + 1])
    } else {
        let frac = ((u - cdf[bin]) / w).clamp(0.0, 1.0);
        nu_edges[bin] + (nu_edges[bin + 1] - nu_edges[bin]) * frac
    }
}

/// Evaluates the exact 1-D Monge optimal transport map $T_{a \to b}(\nu) = P_b^{-1}(P_a(\nu))$
/// mapping a log2-frequency coordinate `nu_query` from spectrum `density_a` onto `density_b`.
#[must_use]
pub fn eval_monge_quantile_transport_1d(
    nu_edges: &[f64],
    density_a: &[f64],
    density_b: &[f64],
    nu_query: f64,
) -> f64 {
    let b = density_a.len().min(density_b.len());
    if b == 0 || nu_edges.len() != b + 1 {
        return nu_query;
    }
    let (Some((pa, cdf_a)), Some((pb, cdf_b))) = (
        normalize_density_and_cdf(&density_a[..b]),
        normalize_density_and_cdf(&density_b[..b]),
    ) else {
        return nu_query;
    };

    // Forward CDF u = P_a(nu_query).
    let u = if nu_query <= nu_edges[0] {
        0.0
    } else if nu_query >= nu_edges[b] {
        1.0
    } else {
        let idx = nu_edges[1..=b]
            .partition_point(|&edge| edge < nu_query)
            .min(b - 1);
        let span = (nu_edges[idx + 1] - nu_edges[idx]).max(1.0e-18);
        let frac = ((nu_query - nu_edges[idx]) / span).clamp(0.0, 1.0);
        (cdf_a[idx] + pa[idx] * frac).clamp(0.0, 1.0)
    };

    // Inverse quantile P_b^{-1}(u).
    let mut ib = 0_usize;
    while ib + 1 < b && cdf_b[ib + 1] < u {
        ib += 1;
    }
    while ib + 1 < b && pb[ib] <= 1.0e-30 {
        ib += 1;
    }
    eval_quantile_on_bin(nu_edges, &cdf_b, &pb, ib, u)
}

/// Computes exact closed-form 1-D Wasserstein optimal transport (`delta_log2_fc_oct`, `W_1`,
/// `W_2`, and rigid-translation `coherence`) between non-negative spectral densities `density_a`
/// and `density_b` over strictly increasing log2-frequency bin edges `nu_edges` (`len = B + 1`).
#[must_use]
pub fn compute_wasserstein_transport_1d(
    nu_edges: &[f64],
    density_a: &[f64],
    density_b: &[f64],
) -> WassersteinTransport1D {
    let b = density_a.len().min(density_b.len());
    if b == 0 || nu_edges.len() != b + 1 {
        return WassersteinTransport1D::default();
    }
    let (Some((pa, cdf_a)), Some((pb, cdf_b))) = (
        normalize_density_and_cdf(&density_a[..b]),
        normalize_density_and_cdf(&density_b[..b]),
    ) else {
        return WassersteinTransport1D::default();
    };

    // Two-pointer sweep over merged quantile breakpoints (`<= 2B` intervals, exact analytical integral).
    let mut ia = 0_usize;
    let mut ib = 0_usize;
    let mut u_lo = 0.0_f64;
    let mut int_d = 0.0_f64;
    let mut int_abs = 0.0_f64;
    let mut int_sq = 0.0_f64;

    while ia < b && ib < b && u_lo < 1.0 - 1.0e-15 {
        while ia < b && cdf_a[ia + 1] <= u_lo + 1.0e-15 {
            ia += 1;
        }
        while ib < b && cdf_b[ib + 1] <= u_lo + 1.0e-15 {
            ib += 1;
        }
        if ia >= b || ib >= b {
            break;
        }
        let u_hi = cdf_a[ia + 1].min(cdf_b[ib + 1]).min(1.0);
        let du = u_hi - u_lo;
        if du > 1.0e-15 {
            let d0 = eval_quantile_on_bin(nu_edges, &cdf_b, &pb, ib, u_lo)
                - eval_quantile_on_bin(nu_edges, &cdf_a, &pa, ia, u_lo);
            let d1 = eval_quantile_on_bin(nu_edges, &cdf_b, &pb, ib, u_hi)
                - eval_quantile_on_bin(nu_edges, &cdf_a, &pa, ia, u_hi);
            int_d += 0.5 * (d0 + d1) * du;
            int_sq += (d0 * d0 + d0 * d1 + d1 * d1) * du / 3.0;
            if d0 * d1 >= 0.0 {
                int_abs += 0.5 * (d0.abs() + d1.abs()) * du;
            } else {
                let denom = d0.abs() + d1.abs();
                if denom > 1.0e-18 {
                    int_abs += 0.5 * (d0 * d0 + d1 * d1) / denom * du;
                }
            }
        }
        u_lo = u_hi;
    }

    let w1 = int_abs.max(0.0);
    let w2 = int_sq.max(0.0).sqrt();
    let coherence = if w1 > 1.0e-12 && w2 > 1.0e-12 {
        let dir_coh = (int_d.abs() / w1).clamp(0.0, 1.0);
        let rigid_coh = (int_d.abs() / w2).clamp(0.0, 1.0);
        (dir_coh * rigid_coh).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let is_coherent =
        int_d.abs() >= WASSERSTEIN_MIN_SHIFT_OCT && coherence >= WASSERSTEIN_MIN_COHERENCE;

    WassersteinTransport1D {
        delta_log2_fc_oct: int_d,
        w1_distance_oct: w1,
        w2_distance_oct: w2,
        coherence,
        is_coherent_pole_translation: is_coherent,
    }
}

/// Computes the exact 1-D McCann Wasserstein displacement-interpolation geodesic
/// $Q_t(u) = (1 - t) P_a^{-1}(u) + t P_b^{-1}(u)$ projected back onto the `B` histogram bins
/// defined by `nu_edges` (`len = B + 1`), guaranteeing unimodal single-peak transport with zero
/// bimodal crossfade ghost peaks.
#[must_use]
pub fn interpolate_wasserstein_geodesic_1d(
    nu_edges: &[f64],
    density_a: &[f64],
    density_b: &[f64],
    t: f64,
) -> Vec<f64> {
    let b = density_a.len().min(density_b.len());
    let mut out = vec![0.0_f64; b];
    if b == 0 || nu_edges.len() != b + 1 {
        return out;
    }
    let tc = t.clamp(0.0, 1.0);
    let (Some((pa, cdf_a)), Some((pb, cdf_b))) = (
        normalize_density_and_cdf(&density_a[..b]),
        normalize_density_and_cdf(&density_b[..b]),
    ) else {
        return out;
    };

    let mut ia = 0_usize;
    let mut ib = 0_usize;
    let mut u_lo = 0.0_f64;

    while ia < b && ib < b && u_lo < 1.0 - 1.0e-15 {
        while ia < b && cdf_a[ia + 1] <= u_lo + 1.0e-15 {
            ia += 1;
        }
        while ib < b && cdf_b[ib + 1] <= u_lo + 1.0e-15 {
            ib += 1;
        }
        if ia >= b || ib >= b {
            break;
        }
        let u_hi = cdf_a[ia + 1].min(cdf_b[ib + 1]).min(1.0);
        let du = u_hi - u_lo;
        if du > 1.0e-15 {
            let x0 = (1.0 - tc) * eval_quantile_on_bin(nu_edges, &cdf_a, &pa, ia, u_lo)
                + tc * eval_quantile_on_bin(nu_edges, &cdf_b, &pb, ib, u_lo);
            let x1 = (1.0 - tc) * eval_quantile_on_bin(nu_edges, &cdf_a, &pa, ia, u_hi)
                + tc * eval_quantile_on_bin(nu_edges, &cdf_b, &pb, ib, u_hi);
            let lo = x0.min(x1);
            let hi = x0.max(x1);
            if hi - lo <= 1.0e-12 {
                let mid = 0.5 * (lo + hi);
                let dst = nu_edges[1..=b].partition_point(|&e| e < mid).min(b - 1);
                out[dst] += du;
            } else {
                let inv_span = 1.0 / (hi - lo);
                let start_b = nu_edges[1..=b].partition_point(|&e| e <= lo).min(b - 1);
                for dst in start_b..b {
                    let e_lo = nu_edges[dst];
                    if e_lo >= hi {
                        break;
                    }
                    let e_hi = nu_edges[dst + 1];
                    let ov = (hi.min(e_hi) - lo.max(e_lo)).max(0.0);
                    if ov > 0.0 {
                        out[dst] += du * (ov * inv_span);
                    }
                }
            }
        }
        u_lo = u_hi;
    }
    out
}

/// Converts a pair of `16`-band `WindowInvariants` log-magnitude spectra (dB) on shared valid
/// bands into exact gain-invariant 1-D Wasserstein spectral transport metrics (`< 1 us`).
#[must_use]
pub(super) fn compute_band16_wasserstein_transport(
    a: &WindowInvariants,
    b: &WindowInvariants,
    sample_rate_hz: f64,
) -> Option<WassersteinTransport1D> {
    let shared = a.band16_valid_mask & b.band16_valid_mask;
    if shared.count_ones() < 6 {
        return None;
    }
    let sr = sample_rate_hz.max(8_000.0);
    let nu_min = BAND16_F_MIN_HZ.log2();
    let nu_max = BAND16_F_MAX_HZ
        .min(0.45 * sr)
        .max(BAND16_F_MIN_HZ * 2.0)
        .log2();
    let d_nu = (nu_max - nu_min) / 16.0;
    let mut nu_edges = [0.0_f64; 17];
    for (i, slot) in nu_edges.iter_mut().enumerate() {
        *slot = nu_min + (i as f64) * d_nu;
    }

    let mut max_a = f64::NEG_INFINITY;
    let mut max_b = f64::NEG_INFINITY;
    for k in 0..16 {
        if (shared & (1_u16 << k)) != 0 {
            max_a = max_a.max(a.band16_bla_db[k]);
            max_b = max_b.max(b.band16_bla_db[k]);
        }
    }
    let mut pa = [0.0_f64; 16];
    let mut pb = [0.0_f64; 16];
    for k in 0..16 {
        if (shared & (1_u16 << k)) != 0 {
            // Gain-invariant relative power spectral density (`10^(0.1 * (dB - max_dB))`).
            pa[k] = 10.0_f64.powf(0.1 * (a.band16_bla_db[k] - max_a).max(-60.0));
            pb[k] = 10.0_f64.powf(0.1 * (b.band16_bla_db[k] - max_b).max(-60.0));
        }
    }
    Some(compute_wasserstein_transport_1d(&nu_edges, &pa, &pb))
}

/// Evaluates cumulative adjacent-knot 1-D Wasserstein transport across an ordered sequence of
/// V-fold sweep spectra (`spectra_db.len() >= 2`), returning net octave translation, total
/// Wasserstein path length, and sweep coherence.
#[must_use]
pub fn analyze_vfold_sweep_pole_transport(
    nu_edges: &[f64],
    spectra_density: &[&[f64]],
) -> WassersteinTransport1D {
    if spectra_density.len() < 2 {
        return WassersteinTransport1D::default();
    }
    let mut net_delta = 0.0_f64;
    let mut sum_w1 = 0.0_f64;
    let mut sum_w2_sq = 0.0_f64;
    let mut min_coh = 1.0_f64;
    for pair in spectra_density.windows(2) {
        let tr = compute_wasserstein_transport_1d(nu_edges, pair[0], pair[1]);
        net_delta += tr.delta_log2_fc_oct;
        sum_w1 += tr.w1_distance_oct;
        sum_w2_sq += tr.w2_distance_oct * tr.w2_distance_oct;
        if tr.w1_distance_oct > 1.0e-3 {
            min_coh = min_coh.min(tr.coherence);
        }
    }
    let end_tr = compute_wasserstein_transport_1d(
        nu_edges,
        spectra_density[0],
        spectra_density[spectra_density.len() - 1],
    );
    let coh = end_tr.coherence.min(min_coh).clamp(0.0, 1.0);
    let is_coherent =
        net_delta.abs() >= WASSERSTEIN_MIN_SHIFT_OCT && coh >= WASSERSTEIN_MIN_COHERENCE;
    WassersteinTransport1D {
        delta_log2_fc_oct: net_delta,
        w1_distance_oct: sum_w1,
        w2_distance_oct: sum_w2_sq.sqrt(),
        coherence: coh,
        is_coherent_pole_translation: is_coherent,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn log2_grid_edges(b: usize, f_lo: f64, f_hi: f64) -> Vec<f64> {
        let lo = f_lo.log2();
        let hi = f_hi.log2();
        (0..=b)
            .map(|i| lo + (hi - lo) * (i as f64) / (b as f64))
            .collect()
    }

    fn gaussian_peak(edges: &[f64], fc_hz: f64, sigma_oct: f64) -> Vec<f64> {
        let mu = fc_hz.log2();
        edges
            .windows(2)
            .map(|w| {
                let c = 0.5 * (w[0] + w[1]);
                let z = (c - mu) / sigma_oct;
                (-0.5 * z * z).exp()
            })
            .collect()
    }

    #[test]
    fn test_wasserstein_1d_exact_shift_gain_invariance_q_rejection_and_unimodal_geodesic() {
        let edges = log2_grid_edges(32, 80.0, 14_000.0);
        let p_lo = gaussian_peak(&edges, 350.0, 0.28);
        let p_hi = gaussian_peak(&edges, 1_400.0, 0.28);

        // 1. Exact +2.0 octave rigid translation & Monge map.
        let tr = compute_wasserstein_transport_1d(&edges, &p_lo, &p_hi);
        assert!(tr.is_coherent_pole_translation, "tr={tr:?}");
        assert!(
            (tr.delta_log2_fc_oct - 2.0).abs() < 0.05 && (tr.w1_distance_oct - 2.0).abs() < 0.05,
            "expected +2.0 oct shift, got {tr:?}"
        );
        assert!(tr.coherence > 0.95, "tr={tr:?}");
        let mapped = eval_monge_quantile_transport_1d(&edges, &p_lo, &p_hi, 350.0_f64.log2());
        assert!((2.0_f64.powf(mapped) - 1_400.0).abs() < 60.0);

        // 2. Exact gain invariance (`10x` scalar scale => 0 shift).
        let p_scaled: Vec<f64> = p_lo.iter().map(|&v| v * 10.0).collect();
        let tr_gain = compute_wasserstein_transport_1d(&edges, &p_lo, &p_scaled);
        assert!(tr_gain.w1_distance_oct < 1.0e-12 && !tr_gain.is_coherent_pole_translation);

        // 3. Symmetric Q/bandwidth widening around fixed 700 Hz is NOT a pole translation.
        let p_narrow = gaussian_peak(&edges, 700.0, 0.22);
        let p_wide = gaussian_peak(&edges, 700.0, 0.90);
        let tr_q = compute_wasserstein_transport_1d(&edges, &p_narrow, &p_wide);
        assert!(
            !tr_q.is_coherent_pole_translation && tr_q.coherence < 0.25,
            "symmetric Q widening must not classify as translation: {tr_q:?}"
        );

        // 4. Unimodal McCann geodesic midpoint vs bimodal linear crossfade.
        let geo_mid = interpolate_wasserstein_geodesic_1d(&edges, &p_lo, &p_hi, 0.5);
        let sum_geo: f64 = geo_mid.iter().sum();
        assert!((sum_geo - 1.0).abs() < 1.0e-12);
        let mut local_maxima = 0_usize;
        let mut peak_bin = 0_usize;
        let mut peak_val = 0.0_f64;
        for i in 0..geo_mid.len() {
            if geo_mid[i] > peak_val {
                peak_val = geo_mid[i];
                peak_bin = i;
            }
            let prev = if i > 0 { geo_mid[i - 1] } else { 0.0 };
            let next = if i + 1 < geo_mid.len() {
                geo_mid[i + 1]
            } else {
                0.0
            };
            if geo_mid[i] > prev && geo_mid[i] >= next && geo_mid[i] > 0.05 * peak_val.max(0.05) {
                local_maxima += 1;
            }
        }
        assert_eq!(local_maxima, 1, "Wasserstein geodesic must stay unimodal");
        let fc_mid = 2.0_f64.powf(0.5 * (edges[peak_bin] + edges[peak_bin + 1]));
        let fc_geo_true = (350.0_f64 * 1_400.0).sqrt(); // 700 Hz
        assert!(
            (fc_mid - fc_geo_true).abs() / fc_geo_true < 0.15,
            "geodesic midpoint peak {fc_mid:.1} Hz vs geometric mean {fc_geo_true:.1} Hz"
        );

        // 5. Multi-knot V-fold sweep path aggregation.
        let p_mid = gaussian_peak(&edges, 700.0, 0.28);
        let sweep_tr = analyze_vfold_sweep_pole_transport(&edges, &[&p_lo, &p_mid, &p_hi]);
        assert!(
            sweep_tr.is_coherent_pole_translation
                && (sweep_tr.delta_log2_fc_oct - 2.0).abs() < 0.08
        );
    }

    #[test]
    fn test_vfold_resonant_sweep_routes_wasserstein_pole_translation_to_strip_l_log2_fc() {
        use dnam_vm::Tier;
        use dnam_vm::bin::{AfarsTargetKind, StripLParam};

        use crate::solver::afars::board::{
            CircuitUnionBoardConfig, build_simo_circuit_union_board,
        };
        use crate::solver::afars::router::route_controls_from_audio_observables;
        use crate::solver::afars::stem::{AfarsControlMeta, AfarsControlStem, SweepWindowSlice};

        let sr = 48_000.0;
        let n_sw = 12_288_usize;
        let mut rng = 0xCAFE_BABE_1234_5678_u64;
        let dry_sw: Vec<f64> = (0..n_sw)
            .map(|_| {
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (((rng >> 32) as f64) / ((1_u64 << 31) as f64) - 1.0) * 0.45
            })
            .collect();
        let bp_filt = |inp: &[f64], fc_hz: f64| -> Vec<f64> {
            let g = (core::f64::consts::PI * fc_hz / sr).tan();
            let k = 0.28_f64;
            let a1 = 1.0 / (1.0 + g * (g + k));
            let a2 = g * a1;
            let a3 = g * a2;
            let (mut s1, mut s2) = (0.0_f64, 0.0_f64);
            inp.iter()
                .map(|&u| {
                    let v3 = u - s2;
                    let v1 = a1 * s1 + a2 * v3;
                    let v2 = s2 + a2 * s1 + a3 * v3;
                    s1 = 2.0 * v1 - s1;
                    s2 = 2.0 * v2 - s2;
                    v1
                })
                .collect()
        };
        let wet_piv = bp_filt(&dry_sw, 900.0);
        let mut wet_wah = vec![0.0_f64; n_sw];
        wet_wah[..4_096].copy_from_slice(&bp_filt(&dry_sw[..4_096], 350.0));
        wet_wah[4_096..8_192].copy_from_slice(&bp_filt(&dry_sw[4_096..8_192], 900.0));
        wet_wah[8_192..].copy_from_slice(&bp_filt(&dry_sw[8_192..], 2_200.0));
        let wah_wins = [
            SweepWindowSlice {
                start_frame: 256,
                end_frame: 3_840,
                switch_opts: [0; 16],
                u_norm: [
                    -0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                ],
                weight: 1.0,
            },
            SweepWindowSlice {
                start_frame: 4_352,
                end_frame: 7_936,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                weight: 1.0,
            },
            SweepWindowSlice {
                start_frame: 8_448,
                end_frame: 12_032,
                switch_opts: [0; 16],
                u_norm: [
                    0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                ],
                weight: 1.0,
            },
        ];
        let wah_stems = [
            AfarsControlStem {
                stem_index: 0,
                is_reference_pivot: true,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                dry_l: &dry_sw,
                dry_r: &dry_sw,
                target_l: &wet_piv,
                target_r: &wet_piv,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 1,
                is_reference_pivot: false,
                is_sweep: true,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                dry_l: &dry_sw,
                dry_r: &dry_sw,
                target_l: &wet_wah,
                target_r: &wet_wah,
                sweep_windows: &wah_wins,
                freeze_hold_window: None,
            },
        ];
        let wah_meta = AfarsControlMeta {
            num_controls: 1,
            ..AfarsControlMeta::default()
        };
        let wah_board = build_simo_circuit_union_board(
            None,
            &wah_stems,
            &wah_meta,
            CircuitUnionBoardConfig {
                is_stereo: false,
                ..CircuitUnionBoardConfig::default()
            },
        )
        .unwrap();
        let wah_plan = route_controls_from_audio_observables(
            &wah_board,
            &wah_stems,
            &wah_meta,
            Tier::Lite,
            false,
        );
        assert!(
            wah_plan.per_ctrl_effects[0].pole_translation,
            "resonant V-fold sweep must trigger Wasserstein pole_translation: {:?}",
            wah_plan.per_ctrl_effects[0]
        );
        assert!(wah_plan.per_ctrl_slots[0].iter().any(|&slot| {
            matches!(
                wah_plan.target_kinds[slot],
                AfarsTargetKind::StripL {
                    param: StripLParam::Log2Fc,
                    ..
                }
            )
        }));
    }
}
