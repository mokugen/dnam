//! Data-driven audio-only `8`-domain perceptual divergence weights $w_{s,d}^{\text{StageC}}$
//! shared across `Stage C` control solving and `#7` Contrastive `FiLM`
//! (`REQ-1.6`, `REQ-1.9`, `ADR-0029` Pillar 5).

use crate::error::TrainError;
use crate::perceptual::loss::dual_weights::{N_DUAL_DOMAINS, ULTRA_TAU_SQ, UattDualDomain};
use crate::perceptual::loss::{SharedUattLossEvaluator, UattDomainRawLoss, UattLossWeights};

/// Baseline domain share floor ensuring weakly divergent domains remain guarded (e.g., `oob`).
pub const STAGE_C_DIV_PI_BASE: f64 = 0.02;
/// Divergence gain multiplier scaling normalized domain separation $\rho_{s,d}$ into `Stage C` weights.
pub const STAGE_C_DIV_KAPPA: f64 = 0.35;
/// Upper clamp on normalized per-domain stem divergence $\rho_{s,d} = \Delta_{u,s,d} / \tau_{\text{Ultra},d}$.
pub const STAGE_C_DIV_RHO_CLAMP_MAX: f64 = 8.0;
/// Minimum divergence ratio $\max_d \rho_{s,d}$ triggering `#7` `FiLM` active control-lane leverage anchors.
pub const CONTRASTIVE_ACTIVE_LANE_RHO_THRESHOLD: f64 = 2.0;

const _: () = assert!(STAGE_C_DIV_PI_BASE > 0.0 && STAGE_C_DIV_PI_BASE < 0.2);
const _: () = assert!(STAGE_C_DIV_KAPPA > 0.0 && STAGE_C_DIV_RHO_CLAMP_MAX == 8.0);
const _: () = assert!(CONTRASTIVE_ACTIVE_LANE_RHO_THRESHOLD == 2.0);

/// Audio-only `8`-domain divergence profile comparing an off-center stem $(y_{s,L}, y_{s,R})$
/// against a `StarCenter` reference evaluator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StemDivergenceProfile {
    /// Normalized per-domain divergence $\rho_{s,d} = \sqrt{\max(\text{raw}_d, 0) / \tau_{\text{Ultra},d}^2}$.
    pub rho: [f64; N_DUAL_DOMAINS],
    /// Active domain mask from the `StarCenter` reference evaluator (with `Stereo` masked when `!is_stereo`).
    pub active: [bool; N_DUAL_DOMAINS],
    /// Peak normalized divergence $\max_{d \text{ active}} \rho_{s,d}$.
    pub max_rho: f64,
    /// Ready-to-use `Stage C` / `#7` `FiLM` weights $w_{s,d}^{\text{StageC}}$.
    pub weights: UattLossWeights,
}

/// Returns unit active probe weights across the `12` orthogonal UATT dual domains so
/// [`SharedUattLossEvaluator::eval_and_adjoint`] populates every active domain residual
/// (never returning an `is_mse_only()` vector that would skip perceptual evaluation).
#[must_use]
pub const fn all_active_probe_weights(is_stereo: bool) -> UattLossWeights {
    UattLossWeights {
        w_phase_lock: 1.0,
        w_ltas_erb: 1.0,
        w_harm_fine: 1.0,
        w_skew_5view: 1.0,
        w_dyn_env: 1.0,
        w_mod_am: 1.0,
        w_bispectrum: 1.0,
        w_fm_spin: 1.0,
        w_stereo: if is_stereo { 1.0 } else { 0.0 },
        w_env_ot: 1.0,
        w_oob: 1.0,
        w_rba: 1.0,
        w_tf_sinkhorn: 0.0,
        w_mse: 0.0,
    }
}

/// Converts raw per-domain residuals into normalized divergence ratios $\rho_{s,d}$ and
/// `Stage C` / `#7` `FiLM` perceptual weights $w_{s,d}^{\text{StageC}}$.
#[must_use]
pub fn stem_divergence_profile_from_raw(
    raw: &UattDomainRawLoss,
    mut active: [bool; N_DUAL_DOMAINS],
    is_stereo: bool,
) -> StemDivergenceProfile {
    if !is_stereo {
        active[UattDualDomain::Stereo as usize] = false;
    }
    let raw_arr = raw.as_dual_array();
    let mut rho = [0.0_f64; N_DUAL_DOMAINS];
    let mut max_rho = 0.0_f64;
    let mut unnorm_pi = [0.0_f64; N_DUAL_DOMAINS];
    let mut z_s = 0.0_f64;

    for d in 0..N_DUAL_DOMAINS {
        if !active[d] {
            continue;
        }
        let tau_sq = ULTRA_TAU_SQ[d];
        let r_d = if raw_arr[d].is_finite() && tau_sq > 0.0 {
            (raw_arr[d].max(0.0) / tau_sq).sqrt()
        } else {
            0.0
        };
        rho[d] = r_d;
        if r_d > max_rho {
            max_rho = r_d;
        }
        let pi_d =
            STAGE_C_DIV_PI_BASE + STAGE_C_DIV_KAPPA * r_d.clamp(0.0, STAGE_C_DIV_RHO_CLAMP_MAX);
        unnorm_pi[d] = pi_d;
        z_s += pi_d;
    }

    let mut w = [0.0_f64; N_DUAL_DOMAINS];
    if z_s > 0.0 && z_s.is_finite() {
        for d in 0..N_DUAL_DOMAINS {
            if active[d] && ULTRA_TAU_SQ[d] > 0.0 {
                w[d] = unnorm_pi[d] / (ULTRA_TAU_SQ[d] * z_s);
            }
        }
    }

    let weights = UattLossWeights {
        w_phase_lock: w[UattDualDomain::PhaseLock as usize],
        w_ltas_erb: w[UattDualDomain::LtasErb as usize],
        w_harm_fine: w[UattDualDomain::HarmFine as usize],
        w_skew_5view: w[UattDualDomain::Skew5View as usize],
        w_dyn_env: w[UattDualDomain::DynEnv as usize],
        w_mod_am: w[UattDualDomain::ModAm as usize],
        w_bispectrum: w[UattDualDomain::Bispectrum as usize],
        w_fm_spin: w[UattDualDomain::FmSpin as usize],
        w_stereo: if is_stereo {
            w[UattDualDomain::Stereo as usize]
        } else {
            0.0
        },
        w_env_ot: w[UattDualDomain::EnvOt as usize],
        w_oob: w[UattDualDomain::Oob as usize],
        w_rba: w[UattDualDomain::Rba as usize],
        w_tf_sinkhorn: 0.0,
        w_mse: 0.0,
    };

    StemDivergenceProfile {
        rho,
        active,
        max_rho,
        weights,
    }
}

/// Computes audio-only `8`-domain divergence weights $w_{s,d}^{\text{StageC}}$ comparing stem
/// `(stem_l, stem_r)` against the `StarCenter` reference [`SharedUattLossEvaluator`].
pub fn compute_stem_divergence_profile(
    star_eval: &SharedUattLossEvaluator,
    stem_l: &[f64],
    stem_r: &[f64],
    is_stereo: bool,
) -> Result<StemDivergenceProfile, TrainError> {
    let probe = all_active_probe_weights(is_stereo);
    let bd = star_eval.eval_and_adjoint(stem_l, stem_r, &probe, None, None)?;
    Ok(stem_divergence_profile_from_raw(
        &bd.raw,
        star_eval.active_domain_mask(),
        is_stereo,
    ))
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use crate::perceptual::loss::{UattLossConfig, build_dry_guide_signal};

    use super::*;

    #[test]
    fn test_all_active_probe_weights_never_mse_only_and_respects_stereo() {
        let probe_mono = all_active_probe_weights(false);
        assert!(!probe_mono.is_mse_only());
        assert_eq!(probe_mono.w_stereo, 0.0);
        assert_eq!(probe_mono.w_mse, 0.0);
        assert_eq!(probe_mono.w_tf_sinkhorn, 0.0);
        assert!(probe_mono.needs_bands());

        let probe_stereo = all_active_probe_weights(true);
        assert!(!probe_stereo.is_mse_only());
        assert_eq!(probe_stereo.w_stereo, 1.0);
        assert_eq!(probe_stereo.w_mse, 0.0);
        assert_eq!(probe_stereo.w_tf_sinkhorn, 0.0);
    }

    #[test]
    fn test_compute_stem_divergence_profile_distinguishes_drive_eq_am_and_stereo() {
        let sr = 48_000.0_f64;
        // 16_448 frames with warmup=64 -> sig_len = 16_384 (~0.34133 s >= 0.3413 s) so ModAm + Bispectrum active.
        let n = 16_448_usize;
        let warmup = 64_usize;
        let mut in_l = vec![0.0_f64; n];
        let mut in_r = vec![0.0_f64; n];
        for i in 0..n {
            let t = (i as f64) / sr;
            let env = 0.55 + 0.35 * (TAU * 0.9 * t).sin();
            in_l[i] = env
                * (0.45 * (TAU * 220.0 * t).sin()
                    + 0.25 * (TAU * 440.0 * t).sin()
                    + 0.12 * (TAU * 1_100.0 * t).sin());
            in_r[i] = env
                * (0.45 * (TAU * 220.0 * t + 0.05).sin()
                    + 0.25 * (TAU * 440.0 * t + 0.05).sin()
                    + 0.12 * (TAU * 1_100.0 * t + 0.05).sin());
        }
        let dry_guide = build_dry_guide_signal(&in_l, &in_r, false);
        let y_star_l: Vec<f64> = in_l.iter().map(|&x| 0.55 * x).collect();
        let y_star_r: Vec<f64> = in_r.iter().map(|&x| 0.55 * x).collect();

        let star_eval_stereo = SharedUattLossEvaluator::new_with_repeatability(
            &dry_guide,
            &y_star_l,
            &y_star_r,
            None,
            UattLossConfig {
                sample_rate_hz: sr,
                warmup,
                is_stereo: true,
                single_input: false,
                ..UattLossConfig::default()
            },
        )
        .expect("stereo star evaluator");

        // 1. Asymmetric nonlinear overdrive stem (rich HarmFine + Skew5View).
        let drive_l: Vec<f64> = y_star_l
            .iter()
            .map(|&x| (2.8 * x + 0.45 * x * x).tanh() * 0.6)
            .collect();
        let drive_r: Vec<f64> = y_star_r
            .iter()
            .map(|&x| (2.8 * x + 0.45 * x * x).tanh() * 0.6)
            .collect();
        let p_drive = compute_stem_divergence_profile(&star_eval_stereo, &drive_l, &drive_r, true)
            .expect("drive profile");
        assert!(p_drive.max_rho > CONTRASTIVE_ACTIVE_LANE_RHO_THRESHOLD);
        assert!(
            p_drive.rho[UattDualDomain::HarmFine as usize] > 1.0
                || p_drive.rho[UattDualDomain::Skew5View as usize] > 1.0,
            "drive stem must elevate HarmFine/Skew5View: {:?}",
            p_drive.rho
        );
        assert!(p_drive.weights.w_oob > 0.0 && !p_drive.weights.is_mse_only());

        // 2. Spectral EQ stem (first-order IIR high-shelf boost -> elevated LtasErb + Rba).
        let mut eq_l = vec![0.0_f64; n];
        let mut eq_r = vec![0.0_f64; n];
        let mut prev_l = 0.0_f64;
        let mut prev_r = 0.0_f64;
        for i in 0..n {
            let hp_l = y_star_l[i] - prev_l;
            let hp_r = y_star_r[i] - prev_r;
            prev_l = y_star_l[i];
            prev_r = y_star_r[i];
            eq_l[i] = 0.5 * y_star_l[i] + 1.8 * hp_l;
            eq_r[i] = 0.5 * y_star_r[i] + 1.8 * hp_r;
        }
        let p_eq = compute_stem_divergence_profile(&star_eval_stereo, &eq_l, &eq_r, true)
            .expect("eq profile");
        assert!(
            p_eq.rho[UattDualDomain::LtasErb as usize] > 1.0
                && p_eq.rho[UattDualDomain::Rba as usize] > 1.0,
            "EQ stem must elevate LtasErb & Rba: {:?}",
            p_eq.rho
        );

        // 3. Slow AM stem (9 Hz amplitude tremolo -> elevated ModAm & active Bispectrum).
        let mut am_l = vec![0.0_f64; n];
        let mut am_r = vec![0.0_f64; n];
        for i in 0..n {
            let mod_g = 1.0 + 0.65 * (TAU * 9.0 * (i as f64) / sr).sin();
            am_l[i] = mod_g * y_star_l[i];
            am_r[i] = mod_g * y_star_r[i];
        }
        let p_am = compute_stem_divergence_profile(&star_eval_stereo, &am_l, &am_r, true)
            .expect("am profile");
        assert!(
            p_am.active[UattDualDomain::ModAm as usize]
                && p_am.active[UattDualDomain::Bispectrum as usize],
            "ModAm & Bispectrum must be active on >= 0.3413s clip"
        );
        assert!(
            p_am.rho[UattDualDomain::ModAm as usize] > 1.0,
            "AM stem must elevate ModAm: {:?}",
            p_am.rho
        );

        // 4. Stereo chorus / rotary stem (opposite L/R vibrato delay -> elevated FmSpin, Stereo, EnvOt).
        let mut rot_l = vec![0.0_f64; n];
        let mut rot_r = vec![0.0_f64; n];
        for i in 12..n {
            let t = (i as f64) / sr;
            let lfo = 6.0 * (TAU * 4.5 * t).sin();
            let idx_l = ((i as f64) - 6.0 - lfo).clamp(0.0, (n - 2) as f64);
            let idx_r = ((i as f64) - 6.0 + lfo).clamp(0.0, (n - 2) as f64);
            let i0l = idx_l as usize;
            let fl = idx_l - (i0l as f64);
            let i0r = idx_r as usize;
            let fr = idx_r - (i0r as f64);
            let g_l = 1.0 + 0.35 * (TAU * 4.5 * t).sin();
            let g_r = 1.0 - 0.35 * (TAU * 4.5 * t).sin();
            rot_l[i] = g_l * ((1.0 - fl) * y_star_l[i0l] + fl * y_star_l[i0l + 1]);
            rot_r[i] = g_r * ((1.0 - fr) * y_star_r[i0r] + fr * y_star_r[i0r + 1]);
        }
        let p_rot = compute_stem_divergence_profile(&star_eval_stereo, &rot_l, &rot_r, true)
            .expect("rotary stereo profile");
        assert!(
            p_rot.rho[UattDualDomain::Stereo as usize] > 1.0
                && (p_rot.rho[UattDualDomain::FmSpin as usize] > 0.25
                    || p_rot.rho[UattDualDomain::EnvOt as usize] > 0.25),
            "rotary stem must elevate Stereo + FmSpin/EnvOt: {:?}",
            p_rot.rho
        );
        assert!(p_rot.weights.w_stereo > 0.0);

        // 5. Verify `is_stereo == false` strictly zeroes `w_stereo` & `active[Stereo]`.
        let p_rot_mono = compute_stem_divergence_profile(&star_eval_stereo, &rot_l, &rot_r, false)
            .expect("rotary mono-gated profile");
        assert!(!p_rot_mono.active[UattDualDomain::Stereo as usize]);
        assert_eq!(p_rot_mono.rho[UattDualDomain::Stereo as usize], 0.0);
        assert_eq!(p_rot_mono.weights.w_stereo, 0.0);

        // 6. Verify unnorm_pi normalization matches closed-form pi_d / (tau^2 * Z_s).
        let active = p_rot.active;
        let expected_sum_pi_wt: f64 = UattDualDomain::ALL
            .iter()
            .enumerate()
            .filter(|&(d, _)| active[d])
            .map(|(d, _)| {
                let w_arr = [
                    p_rot.weights.w_phase_lock,
                    p_rot.weights.w_ltas_erb,
                    p_rot.weights.w_harm_fine,
                    p_rot.weights.w_skew_5view,
                    p_rot.weights.w_dyn_env,
                    p_rot.weights.w_mod_am,
                    p_rot.weights.w_bispectrum,
                    p_rot.weights.w_fm_spin,
                    p_rot.weights.w_stereo,
                    p_rot.weights.w_env_ot,
                    p_rot.weights.w_oob,
                    p_rot.weights.w_rba,
                ];
                w_arr[d] * ULTRA_TAU_SQ[d]
            })
            .sum();
        assert!((expected_sum_pi_wt - 1.0).abs() < 1.0e-12);
    }
}
