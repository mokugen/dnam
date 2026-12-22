//! `PiSSA-DoRA` radial magnitude-direction decoupling helpers for `Strip 0` `z_head` `VarPro`
//! (`ADR-0030`, `ref[train.pipeline.control-projection-fit]`).

use dnam_kernels::SONA_V5_FEATURES_PER_STRIP;
use dnam_vm::bin::{AFARS_Z_HEAD_DIM, AfarsTargetKind};

use crate::solver::model::SonaV5ModelF64;

use super::MAX_Z_HEAD_ABS_F64;

/// Relative target RMS threshold (`-12 dB` vs `ReferencePivot`) above which `PiSSA-DoRA` Head `0`
/// is radially gated when `Slot31` or `StripLog2Gain` is routed.
pub const RADIAL_GATE_LOCK_DB: f64 = -12.0;
/// Relative target RMS threshold (`-18 dB` vs `ReferencePivot`) at or below which Head `0` is
/// fully unlocked so `z_head[0] = -1.0` linear-mute cancellation remains exact.
pub const RADIAL_GATE_UNLOCK_DB: f64 = -18.0;

const MIN_POSITIVE_RADIAL_SCALE: f64 = 0.125;
const MIN_STRIP0_LOG2_GAIN: f64 = -3.0;
const MAX_STRIP0_LOG2_GAIN: f64 = 2.0;

const _: () = assert!(RADIAL_GATE_UNLOCK_DB < RADIAL_GATE_LOCK_DB && RADIAL_GATE_LOCK_DB < 0.0);
const _: () = assert!(
    MIN_POSITIVE_RADIAL_SCALE > 0.0 && MIN_STRIP0_LOG2_GAIN < 0.0 && MAX_STRIP0_LOG2_GAIN <= 2.0
);

pub(in super::super) fn has_scalar_gain_target(target_kinds: &[AfarsTargetKind]) -> bool {
    target_kinds.iter().any(|k| {
        matches!(
            k,
            AfarsTargetKind::Slot31 { .. } | AfarsTargetKind::StripLog2Gain { strip: 0 }
        )
    })
}

pub(in super::super) fn find_strip0_log2_gain_index(
    target_kinds: &[AfarsTargetKind],
) -> Option<usize> {
    target_kinds
        .iter()
        .position(|k| matches!(k, AfarsTargetKind::StripLog2Gain { strip: 0 }))
}

/// Returns the positive scalar alignment ratio `beta = <b_0, w_base> / ||w_base||^2` when `Strip 0`
/// Head `0` is collinear with `w_base` (`cos >= 0.99`), or `None` otherwise.
pub(in super::super) fn head0_base_alignment_ratio(model: &SonaV5ModelF64) -> Option<f64> {
    let strip0 = &model.strips[0];
    let mut dot = 0.0_f64;
    let mut nb = 0.0_f64;
    let mut nh = 0.0_f64;
    for ch in 0..2 {
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            let b = strip0.w_ro_lr[ch][f];
            let h = strip0.w_ro_head[0][ch][f];
            dot += b * h;
            nb += b * b;
            nh += h * h;
        }
    }
    if nb <= 1.0e-12 || nh <= 1.0e-12 {
        return None;
    }
    let cos = dot / (nb * nh).sqrt();
    if cos >= 0.99 {
        let ratio = dot / nb;
        (ratio.is_finite() && ratio > 1.0e-6).then_some(ratio)
    } else {
        None
    }
}

pub(super) fn stereo_slice_rms(l: &[f64], r: &[f64], is_stereo: bool) -> f64 {
    let n = l.len().min(r.len());
    if n == 0 {
        return 0.0;
    }
    let mut e = 0.0_f64;
    for i in 0..n {
        e += l[i] * l[i];
        if is_stereo {
            e += r[i] * r[i];
        }
    }
    let denom = if is_stereo {
        2.0 * (n as f64)
    } else {
        n as f64
    };
    (e / denom).sqrt()
}

pub(super) fn relative_target_db(tgt_rms: f64, pivot_rms: f64) -> f64 {
    if tgt_rms > 1.0e-12 {
        20.0 * (tgt_rms / pivot_rms).log10()
    } else {
        -120.0
    }
}

/// Factors the unconstrained radial magnitude `m = 1 + beta * z_free[0]` out of `Strip 0`'s
/// `PiSSA-DoRA` readout and into `theta[g0_idx]` (`StripLog2Gain { strip: 0 }`), preserving the
/// exact subsample readout `g_new * (w_base + sum z_out[k] b_k) == g_cur * (w_base + sum z_free[k] b_k)`
/// while pinning `z_out[0] == 0.0` inside gain bounds. Non-positive or deep-attenuation radial
/// scales (`m <= 0.125`, such as `180 deg` polarity switches) leave `z_free` intact.
pub(super) fn absorb_radial_z0_into_strip0_gain(
    theta: &[f64],
    g0_idx: usize,
    head0_ratio: f64,
    z_free: &[f64; AFARS_Z_HEAD_DIM],
) -> (Vec<f64>, [f64; AFARS_Z_HEAD_DIM]) {
    let m_want = 1.0 + head0_ratio * z_free[0];
    if !m_want.is_finite()
        || m_want <= MIN_POSITIVE_RADIAL_SCALE
        || !head0_ratio.is_finite()
        || head0_ratio <= 1.0e-6
        || g0_idx >= theta.len()
    {
        return (theta.to_vec(), *z_free);
    }
    let th_cur = theta[g0_idx];
    let g_cur = th_cur.clamp(-6.0, 4.0).exp2().clamp(1.0e-6, 4.0);
    let th_new = (th_cur + m_want.log2()).clamp(MIN_STRIP0_LOG2_GAIN, MAX_STRIP0_LOG2_GAIN);
    let g_new = th_new.exp2().clamp(1.0e-6, 4.0);
    let m_act = (g_new / g_cur).max(1.0e-6);

    let mut theta_out = theta.to_vec();
    theta_out[g0_idx] = th_new;
    let mut z_out = [0.0_f64; AFARS_Z_HEAD_DIM];
    let rem_z0 = ((m_want / m_act) - 1.0) / head0_ratio;
    z_out[0] = if rem_z0.abs() < 1.0e-12 {
        0.0
    } else {
        rem_z0.clamp(-MAX_Z_HEAD_ABS_F64, MAX_Z_HEAD_ABS_F64)
    };
    for k in 1..AFARS_Z_HEAD_DIM {
        z_out[k] = (z_free[k] / m_act).clamp(-MAX_Z_HEAD_ABS_F64, MAX_Z_HEAD_ABS_F64);
    }
    (theta_out, z_out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dora_radial_absorption_preserves_exact_effective_readout_with_zero_z0() {
        let theta = vec![0.15, -0.10];
        let z_free = [-0.286, 0.568, -1.116, 0.209, 0.090, -0.014, -0.004, 0.009];
        let (th_new, z_new) = absorb_radial_z0_into_strip0_gain(&theta, 0, 1.0, &z_free);

        assert_eq!(z_new[0], 0.0, "radial coordinate must be absorbed cleanly");
        assert!(
            (th_new[1] - theta[1]).abs() < 1.0e-15,
            "unrelated targets must stay untouched"
        );
        let g_old = theta[0].exp2();
        let g_new = th_new[0].exp2();
        let eff_base_old = g_old * (1.0 + z_free[0]);
        let eff_base_new = g_new * (1.0 + z_new[0]);
        assert!((eff_base_old - eff_base_new).abs() < 1.0e-12);
        for k in 1..AFARS_Z_HEAD_DIM {
            let eff_old = g_old * z_free[k];
            let eff_new = g_new * z_new[k];
            assert!((eff_old - eff_new).abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_dora_radial_absorption_keeps_polarity_inversion_unmodified() {
        let theta = vec![0.0];
        let z_inv = [-2.0, 0.1, -0.2, 0.0, 0.0, 0.0, 0.0, 0.0];
        let (th_new, z_new) = absorb_radial_z0_into_strip0_gain(&theta, 0, 1.0, &z_inv);
        assert_eq!(th_new, theta);
        assert_eq!(z_new, z_inv);
    }

    #[test]
    fn test_dora_radial_absorption_preserves_identity_under_gain_clamp() {
        let theta = vec![1.9];
        let z_boost = [1.5, 0.4, -0.3, 0.0, 0.0, 0.0, 0.0, 0.0];
        let (th_new, z_new) = absorb_radial_z0_into_strip0_gain(&theta, 0, 1.0, &z_boost);
        assert!((th_new[0] - MAX_STRIP0_LOG2_GAIN).abs() < 1.0e-12);
        let g_old = theta[0].exp2();
        let g_new = th_new[0].exp2();
        assert!((g_old * (1.0 + z_boost[0]) - g_new * (1.0 + z_new[0])).abs() < 1.0e-12);
        for k in 1..AFARS_Z_HEAD_DIM {
            assert!((g_old * z_boost[k] - g_new * z_new[k]).abs() < 1.0e-12);
        }
    }
}
