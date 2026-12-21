//! Staggered asymmetric logarithmic ballistic initialization for `SONA v5.0` Atom `D_0..D_3`
//! (`[1.5/40, 5/150, 12/400, 30/1500] ms` attack/release) ensuring step-0 non-collinear 4-lane
//! asymmetric envelope trajectories, unity-gain step-0 VCA pass-through, and strictly non-zero
//! step-0 gradients across bidirectional `UnifiedLogKneeVca` (`slope > 0` compression/sag &
//! `slope < 0` downward noise-gating) and causal `e_{c-1} -> L_c` LTV couplings (`ADR-0030`,
//! `ref[train.pipeline.backbone-trajectory-opt]`).

use crate::solver::model::{SonaV5StripF64, StripDStageF64};

/// Legacy symmetric logarithmic ballistic time constants `[1.5 ms, 12 ms, 60 ms, 250 ms]` retained
/// for backwards compatibility with symmetric gate bounds and parity harnesses.
pub const STAGGERED_D_TAU_SECONDS: [f64; 4] = [1.5e-3, 12.0e-3, 60.0e-3, 250.0e-3];

/// Canonical staggered 4-lane asymmetric attack time constants `[1.5, 5.0, 12.0, 30.0] ms`
/// spanning fast transient peak attack (`lane 0`) through optical / B+ sag onset (`lane 3`).
pub const STAGGERED_D_TAU_ATK_SECONDS: [f64; 4] = [1.5e-3, 5.0e-3, 12.0e-3, 30.0e-3];

/// Canonical staggered 4-lane asymmetric release time constants `[40, 150, 400, 1500] ms`
/// paired with [`STAGGERED_D_TAU_ATK_SECONDS`] (`tau_rel > tau_atk` across all 4 lanes).
pub const STAGGERED_D_TAU_REL_SECONDS: [f64; 4] = [40.0e-3, 150.0e-3, 400.0e-3, 1_500.0e-3];

const fn derive_staggered_tau_inv_hz(taus_s: [f64; 4]) -> [f64; 4] {
    [
        1.0 / taus_s[0],
        1.0 / taus_s[1],
        1.0 / taus_s[2],
        1.0 / taus_s[3],
    ]
}

/// Continuous-time reciprocal decay rates `1 / tau_l` (`s^-1`) derived at compile time from
/// [`STAGGERED_D_TAU_SECONDS`].
pub const STAGGERED_D_TAU_INV_HZ: [f64; 4] = derive_staggered_tau_inv_hz(STAGGERED_D_TAU_SECONDS);

/// Continuous-time reciprocal attack rates `1 / tau_atk_l` (`s^-1`) derived at compile time from
/// [`STAGGERED_D_TAU_ATK_SECONDS`].
pub const STAGGERED_D_TAU_ATK_INV_HZ: [f64; 4] =
    derive_staggered_tau_inv_hz(STAGGERED_D_TAU_ATK_SECONDS);

/// Continuous-time reciprocal release rates `1 / tau_rel_l` (`s^-1`) derived at compile time from
/// [`STAGGERED_D_TAU_REL_SECONDS`].
pub const STAGGERED_D_TAU_REL_INV_HZ: [f64; 4] =
    derive_staggered_tau_inv_hz(STAGGERED_D_TAU_REL_SECONDS);

/// Default `UnifiedLogKneeVca` soft-knee curvature (`2^-4 = 0.0625`).
pub const STAGGERED_D_DEFAULT_KNEE: f64 = 0.0625;

/// Default log2 knee anchor `log2(STAGGERED_D_DEFAULT_KNEE) = -4.0` preventing `excess_oct <= 0`
/// step-0 VCA gradient clamping across quiet and loud zones.
pub const STAGGERED_D_DEFAULT_L_SCALE: f64 = -4.0;

/// Staggered per-lane linear detector thresholds `[0.02, 0.03, 0.04, 0.05]`.
pub const STAGGERED_D_DEFAULT_THETA_LIN: [f64; 4] = [0.02, 0.03, 0.04, 0.05];

/// Interior diagonal contraction `0.99` on seeded `M_c` stages giving full-rank step-0 Krein–Cayley
/// Jacobians on both skew-symmetric rotations and symmetric contractions while remaining scalar-diagonal.
pub const SEEDED_M_INTERIOR_DIAG: f64 = 0.99;

const _: () = {
    assert!(STAGGERED_D_TAU_SECONDS[0] > 0.0);
    assert!(STAGGERED_D_TAU_SECONDS[0] < STAGGERED_D_TAU_SECONDS[1]);
    assert!(STAGGERED_D_TAU_SECONDS[1] < STAGGERED_D_TAU_SECONDS[2]);
    assert!(STAGGERED_D_TAU_SECONDS[2] < STAGGERED_D_TAU_SECONDS[3]);
    assert!(STAGGERED_D_TAU_INV_HZ[0] > STAGGERED_D_TAU_INV_HZ[1]);
    assert!(STAGGERED_D_TAU_INV_HZ[1] > STAGGERED_D_TAU_INV_HZ[2]);
    assert!(STAGGERED_D_TAU_INV_HZ[2] > STAGGERED_D_TAU_INV_HZ[3]);
    assert!(STAGGERED_D_TAU_INV_HZ[3] == 4.0);
    assert!(STAGGERED_D_TAU_ATK_SECONDS[0] > 0.0);
    assert!(STAGGERED_D_TAU_ATK_SECONDS[0] < STAGGERED_D_TAU_ATK_SECONDS[1]);
    assert!(STAGGERED_D_TAU_ATK_SECONDS[1] < STAGGERED_D_TAU_ATK_SECONDS[2]);
    assert!(STAGGERED_D_TAU_ATK_SECONDS[2] < STAGGERED_D_TAU_ATK_SECONDS[3]);
    assert!(STAGGERED_D_TAU_REL_SECONDS[0] < STAGGERED_D_TAU_REL_SECONDS[1]);
    assert!(STAGGERED_D_TAU_REL_SECONDS[1] < STAGGERED_D_TAU_REL_SECONDS[2]);
    assert!(STAGGERED_D_TAU_REL_SECONDS[2] < STAGGERED_D_TAU_REL_SECONDS[3]);
    let mut l = 0;
    while l < 4 {
        assert!(STAGGERED_D_TAU_ATK_SECONDS[l] <= STAGGERED_D_TAU_SECONDS[l]);
        assert!(STAGGERED_D_TAU_SECONDS[l] <= STAGGERED_D_TAU_REL_SECONDS[l]);
        assert!(STAGGERED_D_TAU_ATK_INV_HZ[l] > STAGGERED_D_TAU_REL_INV_HZ[l]);
        assert!(STAGGERED_D_TAU_REL_INV_HZ[l] > 0.0);
        l += 1;
    }
    assert!(SEEDED_M_INTERIOR_DIAG > 0.90 && SEEDED_M_INTERIOR_DIAG < 1.0);
};

/// Initializes a single `D_c` stage with staggered `[1.5, 12, 60, 250] ms` single-pole ballistic
/// envelope trackers (`lanes 0..2` on `tau_atk_inv_hz`, `lanes 2..4` on `tau_rel_inv_hz`) and
/// exact unity step-0 audio transfer (`vca_slope = 0`, `vca_b_makeup = 0`, `b_dyn = 0`, `w_p = 0`).
/// Asymmetric `[1.5/40, 5/150, 12/400, 30/1500] ms` pairs are armed by `Dynamic-VarPro`.
pub fn seed_staggered_dynamic_stage(d: &mut StripDStageF64) {
    *d = StripDStageF64 {
        tau_atk_inv_hz: [
            STAGGERED_D_TAU_INV_HZ[0],
            STAGGERED_D_TAU_INV_HZ[1],
            0.0,
            0.0,
        ],
        tau_rel_inv_hz: [
            0.0,
            0.0,
            STAGGERED_D_TAU_INV_HZ[2],
            STAGGERED_D_TAU_INV_HZ[3],
        ],
        beta_signed: [0.0; 4],
        beta_rect: [1.0; 4],
        stereo_link: [0.0; 4],
        vca_theta_lin: STAGGERED_D_DEFAULT_THETA_LIN,
        vca_c_knee: [STAGGERED_D_DEFAULT_KNEE; 4],
        vca_l_scale: [STAGGERED_D_DEFAULT_L_SCALE; 4],
        vca_slope: [0.0; 4],
        vca_b_makeup: [0.0; 4],
        w_p: [0.0; 4],
        b_dyn: [0.0; 4],
    };
}

/// Applies staggered ballistic `D_0..D_3` seeding and full-rank interior `M_0..M_4` diagonal
/// seeding (`0.99 * I_4`, preserving `is_mono_4lane_eligible()`) across all stages of `strip`.
pub fn seed_strip_staggered_m_and_d(strip: &mut SonaV5StripF64) {
    for m in 0..dnam_kernels::SONA_V5_STAGES_M {
        for l in 0..4 {
            strip.stages_m[m].cols[l][l] = SEEDED_M_INTERIOR_DIAG;
        }
        strip.stages_m[m].ms_couple = 0.0;
    }
    for c in 0..4 {
        seed_staggered_dynamic_stage(&mut strip.stages_d[c]);
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use crate::linalg::cholesky::factorize_uplo_u_cholesky;
    use crate::solver::eval::strip_bptt::{
        StripHighwayInF64, StripStateF64, StripStepTapeF64, step_strip_forward_f64,
    };
    use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

    use super::*;

    #[test]
    fn test_staggered_d_step0_is_unity_passthrough_with_4_linearly_independent_envelopes() {
        let sr = 48_000.0;
        let mut id_strip = SonaV5StripF64::identity();
        id_strip.w_in_mid = [1.0; 4];
        id_strip.w_ro_lr[0][16..20].copy_from_slice(&[0.25; 4]);
        id_strip.w_ro_lr[1][16..20].copy_from_slice(&[0.25; 4]);
        let mut strip = id_strip;
        for c in 0..4 {
            seed_staggered_dynamic_stage(&mut strip.stages_d[c]);
        }
        let mut st_id = StripStateF64::default();
        let mut st = StripStateF64::default();
        let mut tape = StripStepTapeF64::default();
        let n = 4_096;
        let mut envs = [[0.0_f64; 4_096]; 4];

        for t in 0..n {
            let burst = if (t / 400) % 2 == 0 { 0.85 } else { 0.03 };
            let u = burst * (TAU * 260.0 * (t as f64) / sr).sin();
            let out_id = step_strip_forward_f64(
                &id_strip,
                1.0,
                StripHighwayInF64::from_u_in([u, u]),
                [[0.0; 4]; 2],
                sr,
                true,
                &mut st_id,
                None,
            );
            let out_stagger = step_strip_forward_f64(
                &strip,
                1.0,
                StripHighwayInF64::from_u_in([u, u]),
                [[0.0; 4]; 2],
                sr,
                true,
                &mut st,
                Some(&mut tape),
            );
            assert!(
                (out_stagger.out_lr[0] - out_id.out_lr[0]).abs() < 1.0e-14,
                "D_0..D_3 must be unity pass-through at step 0"
            );
            for l in 0..4 {
                envs[l][t] = st.d_env[0][0][l];
            }
        }

        // Verify all 4 envelope trajectories span a full-rank 4-D subspace (positive-definite Gram).
        let mut gram = vec![0.0_f64; uplo_u_packed_len(4)];
        for c in 0..4 {
            for r in 0..=c {
                let dot: f64 = envs[r].iter().zip(&envs[c]).map(|(&a, &b)| a * b).sum();
                gram[uplo_u_index(r, c)] = dot;
            }
        }
        let chol = factorize_uplo_u_cholesky(4, &gram, 0.0)
            .expect("4 staggered ballistic envelopes must be strictly linearly independent");
        for i in 0..4 {
            assert!(
                chol[uplo_u_index(i, i)] > 1.0e-2,
                "staggered envelope Cholesky pivot {i} collapsed: {}",
                chol[uplo_u_index(i, i)]
            );
        }
    }
}
