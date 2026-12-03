#![forbid(unsafe_code)]
//! `P = 1_024` periodic settled-interior static Time-Invariant (TI) detector with `50/60 Hz`
//! mains projection (`lfo_tracker::periodic_ti`), plus Mode-1 legacy periodic fallback.

use super::mains_and_lag::project_out_mains_harmonics;

const PERIODIC_1024_SAMPLES: usize = 1_024;
const PERIODIC_4096_SUBHARM_SAMPLES: usize = 4 * PERIODIC_1024_SAMPLES;
const PERIODIC_1024_COPRIME_MULTIPLIERS: [usize; 3] = [1, 5, 13];
const PERIODIC_1024_END_TAPER_SKIP: usize = 256;
const PERIODIC_1024_MIN_LEN: usize = 32_768;
const PERIODIC_DRY_MAX_REL_DIFF: f64 = 1.0e-3;
const PERIODIC_WET_TI_MAX_REL_DIFF: f64 = 1.0e-2;
const ACTIVE_CHANNEL_MIN_MEAN_SQ: f64 = 1.0e-12;
const QUAD_DECAY_OFFSET_SAMPLES: usize = 24 * PERIODIC_1024_SAMPLES;
const QUAD_DECAY_BLOCK_SAMPLES: usize = 36 * PERIODIC_1024_SAMPLES;
const QUAD_DECAY_Q0_MIN_RMS: f64 = 1.0e-4;
const QUAD_DECAY_STEP_MAX_RATIO: f64 = 0.75;
const QUAD_DECAY_TOTAL_MAX_RATIO: f64 = 0.35;

const _: () = assert!(
    PERIODIC_1024_SAMPLES == 1_024
        && PERIODIC_4096_SUBHARM_SAMPLES == 4_096
        && PERIODIC_1024_COPRIME_MULTIPLIERS[0] == 1
        && PERIODIC_1024_COPRIME_MULTIPLIERS[1] == 5
        && PERIODIC_1024_COPRIME_MULTIPLIERS[2] == 13
        && PERIODIC_1024_MIN_LEN == 32 * PERIODIC_1024_SAMPLES
        && PERIODIC_DRY_MAX_REL_DIFF < PERIODIC_WET_TI_MAX_REL_DIFF
        && QUAD_DECAY_OFFSET_SAMPLES + 4 * QUAD_DECAY_BLOCK_SAMPLES == 172_032
        && QUAD_DECAY_STEP_MAX_RATIO < 1.0
        && QUAD_DECAY_TOTAL_MAX_RATIO < QUAD_DECAY_STEP_MAX_RATIO
);

fn rel_diff_within_f32(buf: &[f32], start: usize, end: usize, period: usize, tol: f64) -> bool {
    if start >= end || end > buf.len() || start < period {
        return false;
    }
    let (er, ed) = (start..end).fold((0.0_f64, 0.0_f64), |(r, d), i| {
        let (x, y) = (f64::from(buf[i - period]), f64::from(buf[i]));
        (r + x * x, d + (y - x) * (y - x))
    });
    er > 1.0e-12 && (ed / er).sqrt() <= tol
}

fn rel_diff_within_f64(buf: &[f64], start: usize, end: usize, period: usize, tol: f64) -> bool {
    if start >= end || end > buf.len() || start < period {
        return false;
    }
    let (er, ed) = (start..end).fold((0.0_f64, 0.0_f64), |(r, d), i| {
        let (x, y) = (buf[i - period], buf[i]);
        (r + x * x, d + (y - x) * (y - x))
    });
    er > 1.0e-12 && (ed / er).sqrt() <= tol
}

#[inline]
fn settled_interior_bounds(n: usize) -> (usize, usize) {
    let start = (n / 2).max(48_000).min(n.saturating_sub(16_384));
    let end = n.saturating_sub(PERIODIC_1024_END_TAPER_SKIP);
    (start, end)
}

/// Returns `true` when `dry_l[..n]` is strictly `P = 1_024`-periodic on its settled interior
/// across coprime lag multipliers `[1, 5, 13] * 1_024`.
#[must_use]
pub(super) fn is_dry_periodic_1024(dry_l: &[f32], n: usize) -> bool {
    if n < PERIODIC_1024_MIN_LEN || dry_l.len() < n {
        return false;
    }
    let (start, end) = settled_interior_bounds(n);
    PERIODIC_1024_COPRIME_MULTIPLIERS.into_iter().all(|k| {
        let p = k * PERIODIC_1024_SAMPLES;
        rel_diff_within_f32(dry_l, start + p, end, p, PERIODIC_DRY_MAX_REL_DIFF)
    })
}

#[inline]
fn mean_sq_f64(sig: &[f64]) -> f64 {
    if sig.is_empty() {
        return 0.0;
    }
    sig.iter().map(|&v| v * v).sum::<f64>() / (sig.len() as f64)
}

fn is_quad_decay_ti(sig: &[f64], end: usize) -> bool {
    let needed = QUAD_DECAY_OFFSET_SAMPLES + 4 * QUAD_DECAY_BLOCK_SAMPLES;
    if end < needed || sig.len() < needed {
        return false;
    }
    let mut q = [0.0_f64; 4];
    for (b, slot) in q.iter_mut().enumerate() {
        let s0 = QUAD_DECAY_OFFSET_SAMPLES + b * QUAD_DECAY_BLOCK_SAMPLES;
        let s1 = s0 + QUAD_DECAY_BLOCK_SAMPLES;
        let diff_sq: f64 = (s0..s1)
            .map(|i| {
                let d = sig[i] - sig[i - PERIODIC_1024_SAMPLES];
                d * d
            })
            .sum();
        *slot = (diff_sq / (QUAD_DECAY_BLOCK_SAMPLES as f64)).sqrt();
    }
    q[0] > QUAD_DECAY_Q0_MIN_RMS
        && q[1] < QUAD_DECAY_STEP_MAX_RATIO * q[0]
        && q[2] < QUAD_DECAY_STEP_MAX_RATIO * q[1]
        && q[3] < QUAD_DECAY_STEP_MAX_RATIO * q[2]
        && q[3] < QUAD_DECAY_TOTAL_MAX_RATIO * q[0]
}

fn is_channel_periodic_ti(sig: &[f64], n: usize) -> bool {
    let (start, end) = settled_interior_bounds(n);
    if mean_sq_f64(&sig[start.min(end)..end]) <= ACTIVE_CHANNEL_MIN_MEAN_SQ {
        return false;
    }
    let interior_ok = PERIODIC_1024_COPRIME_MULTIPLIERS.into_iter().all(|k| {
        let p = k * PERIODIC_1024_SAMPLES;
        rel_diff_within_f64(sig, start + p, end, p, PERIODIC_WET_TI_MAX_REL_DIFF)
    });
    if interior_ok {
        return true;
    }
    let tail_start = ((3 * n) / 4).min(n.saturating_sub(16_384));
    let tail_ok = PERIODIC_1024_COPRIME_MULTIPLIERS.into_iter().all(|k| {
        let p = k * PERIODIC_1024_SAMPLES;
        rel_diff_within_f64(sig, tail_start + p, end, p, PERIODIC_WET_TI_MAX_REL_DIFF)
    });
    if tail_ok {
        return true;
    }
    let sub4_ok = PERIODIC_1024_COPRIME_MULTIPLIERS.into_iter().all(|k| {
        let p = k * PERIODIC_4096_SUBHARM_SAMPLES;
        rel_diff_within_f64(sig, start + p, end, p, PERIODIC_WET_TI_MAX_REL_DIFF)
    });
    sub4_ok || is_quad_decay_ti(sig, end)
}

fn is_raw_sub4_ti(sig: &[f32], n: usize) -> bool {
    let (start, end) = settled_interior_bounds(n);
    PERIODIC_1024_COPRIME_MULTIPLIERS.into_iter().all(|k| {
        let p = k * PERIODIC_4096_SUBHARM_SAMPLES;
        rel_diff_within_f32(sig, start + p, end, p, PERIODIC_WET_TI_MAX_REL_DIFF)
    })
}

/// Returns `true` when `dry_l` is `P = 1_024`-periodic and `wet_l` (plus active `wet_r` if stereo),
/// after `project_out_mains_harmonics`, satisfies settled-interior `P = 1_024` / `4*P = 4_096`
/// repeatability or monotone 4-quadrant exponential `P = 1_024` residual decay.
#[must_use]
pub(super) fn is_periodic_static_ti_1024(
    dry_l: &[f32],
    wet_l: &[f32],
    wet_r: Option<&[f32]>,
    n: usize,
) -> bool {
    if !is_dry_periodic_1024(dry_l, n) || wet_l.len() < n || wet_r.is_some_and(|wr| wr.len() < n) {
        return false;
    }
    let ok_l = is_raw_sub4_ti(&wet_l[..n], n) || {
        let mut wl64: Vec<f64> = wet_l[..n].iter().map(|&v| f64::from(v)).collect();
        project_out_mains_harmonics(&mut wl64, true);
        is_channel_periodic_ti(&wl64, n)
    };
    if !ok_l {
        return false;
    }
    wet_r.is_none_or(|wr| {
        if is_raw_sub4_ti(&wr[..n], n) {
            return true;
        }
        let mut wr64: Vec<f64> = wr[..n].iter().map(|&v| f64::from(v)).collect();
        project_out_mains_harmonics(&mut wr64, true);
        mean_sq_f64(&wr64) <= ACTIVE_CHANNEL_MIN_MEAN_SQ || is_channel_periodic_ti(&wr64, n)
    })
}

/// Legacy periodic static-TI fallback (`[16_384, 4_608, n/2, n/3, n/4]`) for Mode-1 / short frames.
#[must_use]
pub(super) fn is_periodic_static_ti_legacy(
    dry_l: &[f32],
    wet_l: &[f32],
    wet_r: Option<&[f32]>,
    n: usize,
) -> bool {
    [16_384_usize, 4_608, n / 2, n / 3, n / 4]
        .into_iter()
        .any(|p| {
            let end = n.min(4 * p);
            let start = if end >= 3 * p {
                2 * p
            } else {
                p + (p / 8).min(2_048)
            };
            p >= 1_024
                && 2 * p <= n
                && start < end
                && rel_diff_within_f32(dry_l, start, end, p, PERIODIC_DRY_MAX_REL_DIFF)
                && rel_diff_within_f32(wet_l, start, end, p, PERIODIC_WET_TI_MAX_REL_DIFF)
                && wet_r.is_none_or(|wr| {
                    rel_diff_within_f32(wr, start, end, p, PERIODIC_WET_TI_MAX_REL_DIFF)
                })
        })
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use super::*;
    use crate::stimulus::batch::synthesize_sustained_4band_lfo_probe_48k;

    #[test]
    fn test_periodic_ti_1024_accepts_static_nl_hum_and_rejects_active_lfo_and_aperiodic() {
        let n = 192_000_usize;
        let dry = synthesize_sustained_4band_lfo_probe_48k(&[0x51; 256], n);
        assert!(is_dry_periodic_1024(&dry, n));

        let (mut z, mut wl, mut wr) = (0.0_f64, vec![0.0_f32; n], vec![0.0_f32; n]);
        for (i, &x) in dry.iter().enumerate() {
            let t = (i as f64) / 48_000.0;
            z += 0.20 * (f64::from(x) - z);
            let nl = (4.5 * z + 0.12).tanh() - 0.12_f64.tanh();
            let hum = 0.01 * ((TAU * 50.0 * t).sin() + 0.5 * (TAU * 120.0 * t).cos());
            wl[i] = (nl + hum) as f32;
            wr[i] = if i >= 600 { wl[i - 600] } else { 0.0 };
        }
        assert!(
            is_periodic_static_ti_1024(&dry, &wl, Some(&wr), n),
            "ok_l={} ok_r={}",
            is_periodic_static_ti_1024(&dry, &wl, None, n),
            is_periodic_static_ti_1024(&dry, &wr, None, n)
        );

        let lfo_wet: Vec<f32> = wl
            .iter()
            .enumerate()
            .map(|(i, &y)| {
                let am = 1.0 + 0.25 * (TAU * 1.3 * (i as f64) / 48_000.0).sin();
                (f64::from(y) * am) as f32
            })
            .collect();
        assert!(!is_periodic_static_ti_1024(&dry, &lfo_wet, Some(&wr), n));
        assert!(!is_periodic_static_ti_1024(
            &dry,
            &vec![0.0_f32; n],
            None,
            n
        ));

        // Legacy 4,608-sample comb frame fallback
        let p = 4_608_usize;
        let comb: Vec<f32> = (0..2 * p)
            .map(|i| 0.3 * (TAU * 7.0 * ((i % p) as f64) / (p as f64)).sin() as f32)
            .collect();
        assert!(!is_dry_periodic_1024(&comb, 2 * p));
        assert!(!is_periodic_static_ti_1024(&comb, &comb, None, 2 * p));
        assert!(!is_periodic_static_ti_1024(&dry, &wl, Some(&lfo_wet), n));
        assert!(!is_periodic_static_ti_1024(&lfo_wet, &wl, None, n));
        assert!(!rel_diff_within_f32(&dry, 100, 100, 10, 0.1));
        assert!(!rel_diff_within_f64(
            &[0.0_f64; 2_048],
            1_024,
            2_048,
            1_024,
            0.1
        ));
        assert!(is_periodic_static_ti_legacy(
            &comb,
            &comb,
            Some(&comb),
            2 * p
        ));
        assert!(!is_periodic_static_ti_legacy(&comb, &comb, None, 1_000));

        // 1) Mono zero-padded R channel does not block TI; 2) 4*P=4096 subharmonic lock; 3) 4-quadrant decay
        assert!(is_periodic_static_ti_1024(
            &dry,
            &wl,
            Some(&vec![0.0_f32; n]),
            n
        ));
        let sub4: Vec<f32> = dry
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let sign = if (i / 2_048) % 2 == 0 { 1.0 } else { -1.0 };
                (f64::from(x) * (0.7 + 0.3 * sign)) as f32
            })
            .collect();
        assert!(is_periodic_static_ti_1024(&dry, &sub4, None, n));
        let decay_tail: Vec<f32> = (0..n)
            .map(|i| {
                let t = (i as f64) / 48_000.0;
                let env = 0.35 * (-t / 0.85).exp();
                (f64::from(wl[i]) + env * (TAU * 37.0 * t).sin()) as f32
            })
            .collect();
        assert!(is_periodic_static_ti_1024(&dry, &decay_tail, None, n));
        assert!(mean_sq_f64(&[]).abs() < 1.0e-12);
        assert!(!is_quad_decay_ti(&[0.0_f64; 1_024], 1_024));
    }
}
