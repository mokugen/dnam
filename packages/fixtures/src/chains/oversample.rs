//! Linear-phase pure-`f64` cascaded half-band `4x` upsampler and decimator (`HB63 + HB23`).
//!
//! Stage `1x <-> 2x` uses a `63`-tap Kaiser-windowed half-band FIR (`beta = 10.5`, delay `31` `@2x`),
//! Stage `2x <-> 4x` uses a `23`-tap Kaiser-windowed half-band FIR (`beta = 9.0`, delay `11` `@4x`),
//! and a `2`-substep `@4x` alignment buffer brings the round-trip linear identity latency to an
//! exact integer `OVERSAMPLER_4X_LATENCY_1X = 37` samples (`148` `@4x` / `4`).

#![forbid(unsafe_code)]

use super::flush_subnormal_f64;
use core::f64::consts::PI;

const HB63_BETA: f64 = 10.5;
const HB23_BETA: f64 = 9.0;
const HB63_HALF_LEN: usize = 31;
const HB23_HALF_LEN: usize = 11;
const HB63_ODD_COUNT: usize = 16;
const HB23_ODD_COUNT: usize = 6;
const ALIGN_DELAY_4X: usize = 2;
const TOTAL_ROUNDTRIP_DELAY_4X: usize =
    2 * (2 * HB63_HALF_LEN) + 2 * HB23_HALF_LEN + ALIGN_DELAY_4X;

/// Exact integer `1x` sample latency of a round-trip identity pass through [`Oversampler4xF64`].
///
/// Derivation at `4x` sample rate: `2 * (2 * 31) [HB63 up+down] + 2 * 11 [HB23 up+down] + 2 [align] = 148`,
/// giving `148 / 4 = 37` exact `1x` samples.
pub const OVERSAMPLER_4X_LATENCY_1X: usize = TOTAL_ROUNDTRIP_DELAY_4X / 4;

const fn const_sqrt_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let mut y = f64::from_bits((x.to_bits() >> 1) + (0x3ff0_0000_0000_0000_u64 >> 1));
    let mut iter = 0_usize;
    while iter < 8 {
        y = 0.5 * (y + x / y);
        iter += 1;
    }
    y
}

const fn const_bessel_i0(x: f64) -> f64 {
    let half_x_sq = 0.25 * x * x;
    let mut sum = 1.0;
    let mut term = 1.0;
    let mut k = 1_usize;
    while k < 36 {
        let kf = k as f64;
        term *= half_x_sq / (kf * kf);
        sum += term;
        k += 1;
    }
    sum
}

const fn const_halfband_odd_taps<const K: usize>(beta: f64) -> [f64; K] {
    let half_len = 2 * K - 1;
    let half_len_f = half_len as f64;
    let denom = const_bessel_i0(beta);
    let mut taps = [0.0_f64; K];
    let mut odd_sum = 0.0;
    let mut r = 0_usize;
    while r < K {
        let d = (2 * r + 1) as f64;
        let ratio = d / half_len_f;
        let rad_sq = 1.0 - ratio * ratio;
        let rad = if rad_sq > 0.0 {
            const_sqrt_f64(rad_sq)
        } else {
            0.0
        };
        let win = const_bessel_i0(beta * rad) / denom;
        let sign = if r.is_multiple_of(2) { 1.0 } else { -1.0 };
        let h = win * sign / (PI * d);
        taps[r] = h;
        odd_sum += h;
        r += 1;
    }
    let norm = 0.25 / odd_sum;
    let mut idx = 0_usize;
    while idx < K {
        taps[idx] *= norm;
        idx += 1;
    }
    taps
}

const fn const_abs_f64(x: f64) -> f64 {
    if x < 0.0 { -x } else { x }
}

const fn const_halfband_valid<const K: usize>(taps: &[f64; K]) -> bool {
    let mut sum = 0.0;
    let mut r = 0_usize;
    while r < K {
        let val = taps[r];
        if r.is_multiple_of(2) && val <= 0.0 {
            return false;
        }
        if !r.is_multiple_of(2) && val >= 0.0 {
            return false;
        }
        if r > 0 && const_abs_f64(val) >= const_abs_f64(taps[r - 1]) {
            return false;
        }
        sum += val;
        r += 1;
    }
    const_abs_f64(sum - 0.25) < 1.0e-14
}

const HB63_ODD_TAPS: [f64; HB63_ODD_COUNT] = const_halfband_odd_taps::<HB63_ODD_COUNT>(HB63_BETA);
const HB23_ODD_TAPS: [f64; HB23_ODD_COUNT] = const_halfband_odd_taps::<HB23_ODD_COUNT>(HB23_BETA);

const _: () = assert!(
    TOTAL_ROUNDTRIP_DELAY_4X.is_multiple_of(4) && OVERSAMPLER_4X_LATENCY_1X == 37,
    "HB63 + HB23 + 2-substep alignment must yield exact 37-sample 1x latency",
);
const _: () = assert!(const_halfband_valid(&HB63_ODD_TAPS));
const _: () = assert!(const_halfband_valid(&HB23_ODD_TAPS));

#[derive(Clone, Debug)]
struct ChannelState {
    up1_buf: [f64; 32],
    up1_pos: usize,
    up2_buf: [f64; 16],
    up2_pos: usize,
    dec1_buf: [f64; 32],
    dec1_pos: usize,
    dec2_buf: [f64; 64],
    dec2_pos: usize,
}

impl Default for ChannelState {
    fn default() -> Self {
        Self {
            up1_buf: [0.0; 32],
            up1_pos: 0,
            up2_buf: [0.0; 16],
            up2_pos: 0,
            dec1_buf: [0.0; 32],
            dec1_pos: 0,
            dec2_buf: [0.0; 64],
            dec2_pos: 0,
        }
    }
}

impl ChannelState {
    fn reset(&mut self) {
        *self = Self::default();
    }

    #[inline]
    fn upsample_1x_to_2x(&mut self, x: f64) -> [f64; 2] {
        const MASK: usize = 31;
        let pos = self.up1_pos;
        self.up1_buf[pos] = x;

        let mut interp = 0.0;
        let mut r = 0_usize;
        while r < HB63_ODD_COUNT {
            let a = self.up1_buf[pos.wrapping_sub(16 + r) & MASK];
            let b = self.up1_buf[pos.wrapping_sub(15 - r) & MASK];
            interp += HB63_ODD_TAPS[r] * (a + b);
            r += 1;
        }
        let y_even = flush_subnormal_f64(2.0 * interp);
        let y_odd = flush_subnormal_f64(self.up1_buf[pos.wrapping_sub(15) & MASK]);
        self.up1_pos = pos.wrapping_add(1) & MASK;
        [y_even, y_odd]
    }

    #[inline]
    fn upsample_2x_to_4x(&mut self, x2: f64) -> [f64; 2] {
        const MASK: usize = 15;
        let pos = self.up2_pos;
        self.up2_buf[pos] = x2;

        let mut interp = 0.0;
        let mut r = 0_usize;
        while r < HB23_ODD_COUNT {
            let a = self.up2_buf[pos.wrapping_sub(6 + r) & MASK];
            let b = self.up2_buf[pos.wrapping_sub(5 - r) & MASK];
            interp += HB23_ODD_TAPS[r] * (a + b);
            r += 1;
        }
        let z_even = flush_subnormal_f64(2.0 * interp);
        let z_odd = flush_subnormal_f64(self.up2_buf[pos.wrapping_sub(5) & MASK]);
        self.up2_pos = pos.wrapping_add(1) & MASK;
        [z_even, z_odd]
    }

    #[inline]
    fn push_dec1(&mut self, y4: f64) {
        self.dec1_buf[self.dec1_pos] = y4;
        self.dec1_pos = self.dec1_pos.wrapping_add(1) & 31;
    }

    #[inline]
    fn eval_hb23_at(&self, center: usize) -> f64 {
        const MASK: usize = 31;
        let mut sum = 0.5 * self.dec1_buf[center & MASK];
        let mut r = 0_usize;
        while r < HB23_ODD_COUNT {
            let d = 2 * r + 1;
            let a = self.dec1_buf[center.wrapping_sub(d) & MASK];
            let b = self.dec1_buf[center.wrapping_add(d) & MASK];
            sum += HB23_ODD_TAPS[r] * (a + b);
            r += 1;
        }
        flush_subnormal_f64(sum)
    }

    #[inline]
    fn push_dec2(&mut self, y2: f64) {
        self.dec2_buf[self.dec2_pos] = y2;
        self.dec2_pos = self.dec2_pos.wrapping_add(1) & 63;
    }

    #[inline]
    fn decimate_4x_to_1x_aligned(&mut self) -> f64 {
        const MASK2: usize = 63;
        // `last1` holds `p[4n + 3]`. Including `ALIGN_DELAY_4X = 2`, the two `@2x` HB23 outputs
        // `d_2x[2n]` (`q[4n] = p[4n - 2]`, center `4n - 13`) and `d_2x[2n + 1]`
        // (`q[4n + 2] = p[4n]`, center `4n - 11`) sit at `last1 - 16` and `last1 - 14`.
        let last1 = self.dec1_pos.wrapping_sub(1);
        let d_even = self.eval_hb23_at(last1.wrapping_sub(14 + ALIGN_DELAY_4X));
        let d_odd = self.eval_hb23_at(last1.wrapping_sub(12 + ALIGN_DELAY_4X));
        self.push_dec2(d_even);
        self.push_dec2(d_odd);

        // `last2` now holds `d_2x[2n + 1]`. Center tap for `out[n] = (H63 * d_2x)[2n]` is
        // `d_2x[2n - 31]` at `last2 - 32`, with odd offsets spanning `[last2 - 63 ..= last2 - 1]`.
        let center2 = self.dec2_pos.wrapping_sub(1 + (HB63_HALF_LEN + 1));
        let mut sum = 0.5 * self.dec2_buf[center2 & MASK2];
        let mut r = 0_usize;
        while r < HB63_ODD_COUNT {
            let d = 2 * r + 1;
            let a = self.dec2_buf[center2.wrapping_sub(d) & MASK2];
            let b = self.dec2_buf[center2.wrapping_add(d) & MASK2];
            sum += HB63_ODD_TAPS[r] * (a + b);
            r += 1;
        }
        flush_subnormal_f64(sum)
    }
}

/// Internal `4x`-oversampled linear-phase cascaded half-band (`HB63 + HB23`) anti-imaging /
/// anti-aliasing upsampler and decimator used by continuous-time physical signal chains
/// (`Chain-01..18`).
#[derive(Clone, Debug, Default)]
pub struct Oversampler4xF64 {
    left: ChannelState,
    right: ChannelState,
}

impl Oversampler4xF64 {
    /// Clears all internal upsampler, alignment, and decimator ring buffers.
    pub fn reset(&mut self) {
        self.left.reset();
        self.right.reset();
    }

    /// Upsamples `(in_l, in_r)` by `4x`, executes `f_substep` across all four `@4x` substeps,
    /// and decimates back to `1x` with an exact [`OVERSAMPLER_4X_LATENCY_1X`]-sample group delay.
    #[inline]
    pub fn process_frame_4x<F>(&mut self, in_l: f64, in_r: f64, mut f_substep: F) -> [f64; 2]
    where
        F: FnMut(usize, f64, f64) -> [f64; 2],
    {
        let u2_l = self.left.upsample_1x_to_2x(in_l);
        let u2_r = self.right.upsample_1x_to_2x(in_r);

        for (phase2, (&x2_l, &x2_r)) in u2_l.iter().zip(&u2_r).enumerate() {
            let u4_l = self.left.upsample_2x_to_4x(x2_l);
            let u4_r = self.right.upsample_2x_to_4x(x2_r);
            for (phase1, (&w_l, &w_r)) in u4_l.iter().zip(&u4_r).enumerate() {
                let sub = phase2 * 2 + phase1;
                let [y_l, y_r] = f_substep(sub, w_l, w_r);
                self.left.push_dec1(y_l);
                self.right.push_dec1(y_r);
            }
        }

        [
            self.left.decimate_4x_to_1x_aligned(),
            self.right.decimate_4x_to_1x_aligned(),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f64::consts::TAU;

    fn measure_tone_gain_db(os: &mut Oversampler4xF64, freq_hz: f64, fs_hz: f64) -> f64 {
        os.reset();
        let total = 2048_usize;
        let settle = 512_usize;
        let omega = TAU * freq_hz / fs_hz;
        let mut a11 = 0.0_f64;
        let mut a12 = 0.0_f64;
        let mut a22 = 0.0_f64;
        let mut b1 = 0.0_f64;
        let mut b2 = 0.0_f64;
        for n in 0..total {
            let x = (omega * (n as f64)).sin();
            let [yl, yr] = os.process_frame_4x(x, -x, |_sub, l, r| [l, r]);
            assert!((yl + yr).abs() < 1.0e-12);
            if n >= settle {
                let phase = omega * ((n - OVERSAMPLER_4X_LATENCY_1X) as f64);
                let c = phase.cos();
                let s = phase.sin();
                a11 += c * c;
                a12 += c * s;
                a22 += s * s;
                b1 += c * yl;
                b2 += s * yl;
            }
        }
        let det = a11 * a22 - a12 * a12;
        let amp_c = (a22 * b1 - a12 * b2) / det;
        let amp_s = (a11 * b2 - a12 * b1) / det;
        let mag = (amp_c * amp_c + amp_s * amp_s).sqrt();
        20.0 * mag.max(1.0e-12).log10()
    }

    #[test]
    fn test_oversampler_4x_exact_integer_impulse_latency_dc_and_reset() {
        let mut os = Oversampler4xF64::default();
        let mut ir = Vec::with_capacity(96);
        for n in 0..96 {
            let x = if n == 0 { 1.0 } else { 0.0 };
            let [yl, yr] = os.process_frame_4x(x, -0.5 * x, |_sub, l, r| [l, r]);
            assert!((yr + 0.5 * yl).abs() < 1.0e-12);
            ir.push(yl);
        }

        let (peak_idx, &peak_val) = ir
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .expect("non-empty impulse response");
        let sum: f64 = ir.iter().sum();
        assert_eq!(peak_idx, OVERSAMPLER_4X_LATENCY_1X);
        assert_eq!(peak_idx, 37);
        assert!(peak_val > 0.95, "unexpected impulse peak {peak_val}");
        assert!((sum - 1.0).abs() < 1.0e-12, "DC sum drift: {sum}");

        // Linear-phase symmetry around exact sample `n = 37`.
        for off in 1..=36 {
            let diff = (ir[peak_idx - off] - ir[peak_idx + off]).abs();
            assert!(
                diff < 1.0e-12,
                "impulse asymmetry at offset {off}: diff={diff}"
            );
        }

        // Steady-state DC convergence and zero-residual reset.
        os.reset();
        let mut dc_out = 0.0;
        for _ in 0..128 {
            dc_out = os.process_frame_4x(0.8, 0.8, |_sub, l, r| [l, r])[0];
        }
        assert!((dc_out - 0.8).abs() < 1.0e-12, "dc_out={dc_out}");

        os.reset();
        let after_reset = os.process_frame_4x(0.0, 0.0, |_sub, l, r| [l, r]);
        assert!(after_reset[0].abs() <= f64::MIN_POSITIVE);
        assert!(after_reset[1].abs() <= f64::MIN_POSITIVE);
    }

    #[test]
    fn test_oversampler_4x_passband_flatness_across_sample_rates_and_stopband_rejection() {
        let mut os = Oversampler4xF64::default();

        // Passband flatness across 44.1 / 48 / 96 kHz.
        for (fs_hz, max_pass_hz, max_droop_db) in [
            (44_100.0, 18_000.0, 0.05),
            (48_000.0, 19_500.0, 0.05),
            (48_000.0, 20_000.0, 0.07),
            (96_000.0, 20_000.0, 0.01),
        ] {
            for &f_hz in &[250.0, 4_000.0, 12_000.0, max_pass_hz] {
                let db = measure_tone_gain_db(&mut os, f_hz, fs_hz);
                assert!(
                    db.abs() <= max_droop_db,
                    "fs={fs_hz} f={f_hz}: passband gain={db:.4} dB > {max_droop_db} dB"
                );
            }
        }

        // Anti-aliasing / stopband rejection at 32 kHz alias fed inside `@4x` @ 48 kHz (`192 kHz`).
        os.reset();
        let fs_1x = 48_000.0;
        let f_alias = 32_000.0;
        let omega_4x = TAU * f_alias / (4.0 * fs_1x);
        let mut peak_alias = 0.0_f64;
        for n in 0..1024_usize {
            let [yl, _yr] = os.process_frame_4x(0.0, 0.0, |sub, _l, _r| {
                let k = (n * 4 + sub) as f64;
                let alias = (omega_4x * k).sin();
                [alias, alias]
            });
            if n >= 256 {
                peak_alias = peak_alias.max(yl.abs());
            }
        }
        let alias_db = 20.0 * peak_alias.max(1.0e-12).log10();
        assert!(
            alias_db <= -95.0,
            "32 kHz @4x alias rejection expected <= -95 dB, got {alias_db:.2} dB"
        );
    }
}
