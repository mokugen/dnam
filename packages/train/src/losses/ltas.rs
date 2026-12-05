//! Canonical 33-band base-10 1/3-octave frequency partition (`[20 Hz, 20 kHz]`) shared with
//! Schoukens-Pintelon multisines (`dnam-capture`). Perceptual ERBlet LTAS evaluation lives in
//! `perceptual::uatt`.

/// Single frequency interval in the canonical 33-band base-10 1/3-octave LTAS partition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LtasInterval {
    /// Lower interval edge in Hz.
    pub low_hz: f64,
    /// Upper interval edge in Hz.
    pub high_hz: f64,
    /// Whether `low_hz` is inclusive.
    pub include_low: bool,
    /// Whether `high_hz` is inclusive.
    pub include_high: bool,
}

impl LtasInterval {
    /// Geometric center frequency `sqrt(low_hz * high_hz)` in Hz.
    #[inline]
    #[must_use]
    pub fn center_hz(self) -> f64 {
        (self.low_hz * self.high_hz).sqrt()
    }

    /// Tests whether `f_hz` belongs to this interval.
    #[inline]
    #[must_use]
    pub fn contains(self, f_hz: f64) -> bool {
        let lo_ok = if self.include_low {
            f_hz >= self.low_hz
        } else {
            f_hz > self.low_hz
        };
        let hi_ok = if self.include_high {
            f_hz <= self.high_hz
        } else {
            f_hz < self.high_hz
        };
        lo_ok && hi_ok
    }
}

/// Returns the canonical 33-band base-10 1/3-octave intervals over `[20 Hz, 20,000 Hz]`
/// (`ref[train.pipeline.nested-varpro-schur]`: 21 Sub/Low-Mid `[20, 2000)`, 11 HF `[2000, 18000]`, 1 Upper Air `(18000, 20000]`).
#[must_use]
pub fn canonical_ltas_33_intervals_hz() -> [LtasInterval; 33] {
    let edge = |num: i32| -> f64 { 1000.0 * 10.0_f64.powf(f64::from(num) / 20.0) };
    let mut out = [LtasInterval {
        low_hz: 20.0,
        high_hz: 20.0,
        include_low: true,
        include_high: false,
    }; 33];
    let mut idx = 0_usize;

    for j in -17..=2 {
        let lo = if j == -17 { 20.0 } else { edge(2 * j - 1) };
        let hi = edge(2 * j + 1);
        out[idx] = LtasInterval {
            low_hz: lo,
            high_hz: hi,
            include_low: true,
            include_high: false,
        };
        idx += 1;
    }

    out[idx] = LtasInterval {
        low_hz: edge(5),
        high_hz: 2_000.0,
        include_low: true,
        include_high: false,
    };
    idx += 1;
    out[idx] = LtasInterval {
        low_hz: 2_000.0,
        high_hz: edge(7),
        include_low: true,
        include_high: false,
    };
    idx += 1;

    for j in 4..=12 {
        out[idx] = LtasInterval {
            low_hz: edge(2 * j - 1),
            high_hz: edge(2 * j + 1),
            include_low: true,
            include_high: false,
        };
        idx += 1;
    }

    out[idx] = LtasInterval {
        low_hz: edge(25),
        high_hz: 18_000.0,
        include_low: true,
        include_high: true,
    };
    idx += 1;
    out[idx] = LtasInterval {
        low_hz: 18_000.0,
        high_hz: 20_000.0,
        include_low: false,
        include_high: true,
    };
    out
}

/// Returns the 33 geometric center frequencies of [`canonical_ltas_33_intervals_hz`].
#[must_use]
pub fn canonical_ltas_33_centers_hz() -> [f64; 33] {
    canonical_ltas_33_intervals_hz().map(LtasInterval::center_hz)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_canonical_ltas_33_intervals_partition_and_centers() {
        let ivs = canonical_ltas_33_intervals_hz();
        let ctrs = canonical_ltas_33_centers_hz();
        assert_eq!(ivs[0].low_hz, 20.0);
        assert_eq!(ivs[21].low_hz, 2_000.0);
        assert_eq!(ivs[31].high_hz, 18_000.0);
        assert_eq!(ivs[32].high_hz, 20_000.0);
        for (idx, iv) in ivs.iter().enumerate() {
            assert!(iv.low_hz < iv.high_hz);
            assert!(iv.contains(ctrs[idx]));
        }
        assert!(!ivs[0].contains(19.9));
        assert!(ivs[0].contains(20.0));
        assert!(!ivs[32].contains(18_000.0));
        assert!(ivs[32].contains(20_000.0));
        assert!(!ivs[32].contains(20_000.1));
    }
}
