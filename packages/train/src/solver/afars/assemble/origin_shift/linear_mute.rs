//! Linear-mute `SO(8)` `w_ro_head[0]` basis embedding for dead-default (`-inf dBFS`) origin
//! shifting (`ADR-0030`, `REQ-1.6`, `ref[dsp.ctrl.accum.afars-scaling]`).
//!
//! Embeds a strip's active board readout `w_ro_board` directly into `w_ro_head[0]` and
//! Gram–Schmidt orthogonalizes `w_ro_head[1..8]` (preserving `rank == 8` `SO(8)` closure) so
//! `z_head[0] = -1.0` yields exact `base_w_ro_lr === 0.0` at muted defaults with linear wake-up
//! across `Master = 0%..100%` and zero multiplicative `0 * 2^delta == 0` dead-zones.

use dnam_kernels::{SONA_V5_FEATURES_PER_STRIP, SONA_V5_MAX_STRIPS};
use dnam_vm::bin::AFARS_Z_HEAD_DIM;

use crate::solver::afars::ro_head_svd::canonical_tap_mode_head_pattern_28;
use crate::solver::model::SonaV5StripF64;

/// Relative readout norm ratio (`< -18 dB`) triggering linear-mute `z_head` origin shifting.
pub(super) const LINEAR_MUTE_NORM_RATIO_THRESHOLD: f64 = 0.125;

/// Embeds `strip.w_ro_lr` directly into `strip.w_ro_head[0]` and Gram–Schmidt orthogonalizes
/// `strip.w_ro_head[1..8]` (padding any rank-deficient slot with tap-mode-orthogonal patterns),
/// guaranteeing exact `z_head[0] = -1.0 -> w_ro_lr === 0.0` linear mute with full `rank == 8`
/// `SO(8)` subspace closure (`ADR-0030`, `REQ-1.6`).
pub fn ensure_strip_linear_mute_head_span(strip: &mut SonaV5StripF64) {
    const VEC_LEN: usize = 2 * SONA_V5_FEATURES_PER_STRIP;
    let mut v0 = [0.0_f64; VEC_LEN];
    v0[..SONA_V5_FEATURES_PER_STRIP].copy_from_slice(&strip.w_ro_lr[0]);
    v0[SONA_V5_FEATURES_PER_STRIP..].copy_from_slice(&strip.w_ro_lr[1]);
    let n0 = v0.iter().map(|&x| x * x).sum::<f64>().sqrt();
    if n0 <= 1.0e-6 {
        return;
    }
    let mut u0 = v0;
    for x in &mut u0 {
        *x /= n0;
    }

    let mut cands: Vec<([f64; VEC_LEN], f64)> = Vec::with_capacity(2 * AFARS_Z_HEAD_DIM);
    for k in 0..AFARS_Z_HEAD_DIM {
        let mut v = [0.0_f64; VEC_LEN];
        v[..SONA_V5_FEATURES_PER_STRIP].copy_from_slice(&strip.w_ro_head[k][0]);
        v[SONA_V5_FEATURES_PER_STRIP..].copy_from_slice(&strip.w_ro_head[k][1]);
        let nrm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if nrm > 1.0e-6 {
            cands.push((v, nrm));
        }
    }
    let inv_s2 = core::f64::consts::FRAC_1_SQRT_2;
    let fallback_norm = n0.clamp(0.15, 2.0);
    for p_idx in 0..AFARS_Z_HEAD_DIM {
        let p28 = canonical_tap_mode_head_pattern_28(p_idx);
        let mut v = [0.0_f64; VEC_LEN];
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            v[f] = p28[f] * inv_s2;
            v[SONA_V5_FEATURES_PER_STRIP + f] = p28[f] * inv_s2;
        }
        cands.push((v, fallback_norm));
    }

    let mut ortho = [[0.0_f64; VEC_LEN]; AFARS_Z_HEAD_DIM];
    let mut scales = [fallback_norm; AFARS_Z_HEAD_DIM];
    ortho[0] = u0;
    scales[0] = n0;
    let mut filled = 1_usize;

    for (mut cand, orig_norm) in cands {
        if filled >= AFARS_Z_HEAD_DIM {
            break;
        }
        for prev in ortho.iter().take(filled) {
            let dot: f64 = cand.iter().zip(prev.iter()).map(|(&a, &b)| a * b).sum();
            for (cv, &pv) in cand.iter_mut().zip(prev.iter()) {
                *cv -= dot * pv;
            }
        }
        let nrm = cand.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if nrm <= 1.0e-5 * orig_norm.max(1.0) {
            continue;
        }
        for x in &mut cand {
            *x /= nrm;
        }
        ortho[filled] = cand;
        scales[filled] = orig_norm.clamp(0.15, 4.0);
        filled += 1;
    }

    strip.w_ro_head[0][0].copy_from_slice(&v0[..SONA_V5_FEATURES_PER_STRIP]);
    strip.w_ro_head[0][1].copy_from_slice(&v0[SONA_V5_FEATURES_PER_STRIP..]);
    for k in 1..filled {
        let sc = scales[k];
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            strip.w_ro_head[k][0][f] = ortho[k][f] * sc;
            strip.w_ro_head[k][1][f] = ortho[k][SONA_V5_FEATURES_PER_STRIP + f] * sc;
        }
    }
}

/// Propagates `Strip 0` linear-mute origin shifting (`w_ro_lr[0] -> 0.0` via `absorbed_z`)
/// algebraically to all upper strips (`s = 1..SONA_V5_MAX_STRIPS`), embedding each active upper
/// strip's readout along `-absorbed_z / ||absorbed_z||^2` in `w_ro_head[s][0..8]` and zeroing
/// `base_w_ro_lr[s]`.
///
/// At muted default `(s_0, u_0)` (`z_afars === 0`), every tier (`Lite`, `Full`, `Pro`, `Ultra`)
/// yields exact `w_ro_eff[s] === 0.0` (`-inf dBFS`), while at active Reference Pivot `w*`
/// (`z_afars === -absorbed_z`), `sum_k (-absorbed_z[k]) * w_ro_head[s][k] === w_ro_board[s]`.
pub(super) fn propagate_linear_mute_to_upper_strips(
    strips: &mut [SonaV5StripF64; SONA_V5_MAX_STRIPS],
    absorbed_z: &[f64; AFARS_Z_HEAD_DIM],
) {
    let z_norm_sq: f64 = absorbed_z.iter().map(|&z| z * z).sum();
    if z_norm_sq <= 1.0e-6 {
        return;
    }
    for strip in strips.iter_mut().skip(1) {
        let upper_norm: f64 = strip
            .w_ro_lr
            .iter()
            .flatten()
            .map(|&v| v * v)
            .sum::<f64>()
            .sqrt();
        if upper_norm <= 1.0e-9 {
            continue;
        }
        let orig = strip.w_ro_lr;
        for k in 0..AFARS_Z_HEAD_DIM {
            let coeff = -absorbed_z[k] / z_norm_sq;
            for ch in 0..2 {
                for f in 0..SONA_V5_FEATURES_PER_STRIP {
                    strip.w_ro_head[k][ch][f] = coeff * orig[ch][f];
                }
            }
        }
        strip.w_ro_lr = [[0.0; SONA_V5_FEATURES_PER_STRIP]; 2];
    }
}

#[cfg(test)]
mod tests {
    use dnam_vm::Tier;
    use dnam_vm::bin::{AfarsTargetKind, OpTQuadParam};

    use super::*;
    use crate::solver::afars::assemble::origin_shift::shift_board_origin_to_default_pose;
    use crate::solver::model::SonaV5ModelF64;

    #[test]
    fn test_linear_mute_origin_shift_zeroes_base_preserves_so8_rank_and_wakes_linearly() {
        let mut board = SonaV5ModelF64::new(48_000.0);
        board.strips[0].w_ro_lr[0][16] = 0.85;
        board.strips[0].w_ro_lr[1][16] = 0.85;
        board.strips[0].w_ro_lr[0][20] = -0.30;
        board.strips[0].w_ro_lr[1][20] = 0.25;
        board.strips[1].w_ro_lr[0][16] = 0.18;
        board.strips[1].w_ro_lr[1][16] = -0.14;
        board.g_di_lr = [0.40, 0.40];
        board.temporal_route.opt_to_lr[0] = [0.50, 0.50];
        ensure_strip_linear_mute_head_span(&mut board.strips[0]);

        // Verify SO(8) rank-8 mutual orthogonality after embedding `w_ro_board` in head 0.
        for i in 0..AFARS_Z_HEAD_DIM {
            let mut ni = 0.0_f64;
            for ch in 0..2 {
                for f in 0..SONA_V5_FEATURES_PER_STRIP {
                    ni += board.strips[0].w_ro_head[i][ch][f].powi(2);
                }
            }
            assert!(ni > 1.0e-3, "head {i} must remain active");
            for j in (i + 1)..AFARS_Z_HEAD_DIM {
                let mut dot = 0.0_f64;
                for ch in 0..2 {
                    for f in 0..SONA_V5_FEATURES_PER_STRIP {
                        dot += board.strips[0].w_ro_head[i][ch][f]
                            * board.strips[0].w_ro_head[j][ch][f];
                    }
                }
                assert!(dot.abs() < 1.0e-11, "heads {i},{j} must be orthogonal");
            }
        }

        // Shift to true muted default `(z_head_0 = [-1, 0..], GDi = -0.40, StripLog2Gain = -6.0, WetScale = -0.5, DynGate = 0.25)`.
        let kinds = [
            AfarsTargetKind::StripLog2Gain { strip: 0 },
            AfarsTargetKind::GDi { ch: 0 },
            AfarsTargetKind::GDi { ch: 1 },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::WetScale,
            },
            AfarsTargetKind::DynGateCh { ch: 0 },
        ];
        let deltas = [-6.0, -0.40, -0.40, -0.50, 0.25];
        let z0 = [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let shifted = shift_board_origin_to_default_pose(&board, Tier::Lite, &kinds, &deltas, &z0);

        // Exact 0.0 (-inf dBFS) readout at muted default, with `StripLog2Gain` held at 0.0 so
        // `w_ro_head[0]` stays unattenuated and wakes linearly at `z_afars = +1.0`!
        assert!(
            shifted.shifted_board.strips[0]
                .w_ro_lr
                .iter()
                .flatten()
                .all(|&v| v == 0.0)
        );
        assert_eq!(shifted.absorbed_deltas[0], 0.0);
        assert!((shifted.shifted_board.strips[0].w_ro_head[0][0][16] - 0.85).abs() < 1.0e-12);
        // Upper strips (`Full`/`Pro`/`Ultra`) must also mute to exact 0.0 at `(s_0, u_0)` and
        // preserve exact Stage B readout at `z_afars = +1.0` (`w*`).
        assert!(
            shifted.shifted_board.strips[1]
                .w_ro_lr
                .iter()
                .flatten()
                .all(|&v| v == 0.0)
        );
        assert!((shifted.shifted_board.strips[1].w_ro_head[0][0][16] - 0.18).abs() < 1.0e-12);
        assert!((shifted.shifted_board.strips[1].w_ro_head[0][1][16] + 0.14).abs() < 1.0e-12);
        assert!(
            shifted
                .shifted_board
                .g_di_lr
                .iter()
                .all(|&v| v.abs() < 1.0e-12)
        );
        assert!((shifted.shifted_board.temporal_route.opt_to_lr[0][0] - 0.25).abs() < 1.0e-12);
        assert!((shifted.dyn_gate_offset[0] - 0.25).abs() < 1.0e-6);
    }
}
