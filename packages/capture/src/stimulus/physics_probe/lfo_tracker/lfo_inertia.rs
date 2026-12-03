#![forbid(unsafe_code)]
//! Polyrhythmic `TSYN` ratio detection (`lfo_tracker::lfo_inertia`).

const POLY_MIN_RATIO_DIFF: f64 = 0.025;
const POLY_MIN_BASE_HZ: f64 = 0.05;

const _: () = assert!(POLY_MIN_RATIO_DIFF > 0.0 && POLY_MIN_BASE_HZ > 0.0);

/// Detects low-integer polyrhythmic ratios `(p, q)` (`3..=8` coprime, excluding `2:1`) across LFOs.
#[must_use]
pub(super) fn detect_polyrhythmic_ratios(freqs_hz: &[f64]) -> Vec<(u8, u8)> {
    let mut ratios = Vec::new();
    for (i, &fi) in freqs_hz.iter().enumerate() {
        for &fj in &freqs_hz[i + 1..] {
            let (lo, hi) = (fi.min(fj), fi.max(fj));
            if let Some((p, q, _)) = (3..=8_u8)
                .flat_map(|p| (1..p).map(move |q| (p, q)))
                .filter(|&(p, q)| {
                    lo > POLY_MIN_BASE_HZ && !matches!((p, q), (4, 2) | (6, 2..=4) | (8, 2 | 4 | 6))
                })
                .map(|(p, q)| (p, q, ((hi / lo) * f64::from(q) / f64::from(p) - 1.0).abs()))
                .filter(|x| x.2 <= POLY_MIN_RATIO_DIFF)
                .min_by(|a, b| a.2.total_cmp(&b.2))
                .filter(|&(p, q, _)| !ratios.contains(&(p, q)))
            {
                ratios.push((p, q));
            }
        }
    }
    ratios
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_detect_polyrhythmic_ratios() {
        let r = detect_polyrhythmic_ratios(&[1.0, 1.5, 2.0, 2.667]);
        assert!(r.contains(&(3, 2)));
        assert!(!r.contains(&(4, 2)));
        assert!(detect_polyrhythmic_ratios(&[0.01, 0.03]).is_empty());
    }
}
