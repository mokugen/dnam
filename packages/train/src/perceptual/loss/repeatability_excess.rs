//! Cancellation-free $C^1$ smooth repeatability excess $\phi_{\mathrm{ex}}$ and unit-matched
//! per-domain repeatability floors (`ADR-0029`, `ref[qual.uatt.repeatability]`).

use core::f64::consts::LN_10;

use crate::perceptual::erblet::N_ERB_BANDS;
use crate::perceptual::rba::RBA_CELLS;
use crate::perceptual::registers::N_REGISTERS;
use crate::perceptual::uatt::repeatability::{PLUS_ONE_DB_SAFETY_LINEAR, RepeatabilityBaseline};

use super::cache::UattLossCache;
use super::dual_weights::{N_DUAL_DOMAINS, ULTRA_PHI_EX_EPS_SQ, UattDualDomain};

const C_LN: f64 = LN_10 / 10.0;

/// Evaluates the $C^1$ smooth excess above repeatability noise floor $f_d$:
///
/// $$\phi_{\mathrm{ex}}(e_d; f_d, \epsilon_s) = \frac{1}{2}\left((e_d - f_d) + \sqrt{(e_d - f_d)^2 + \epsilon_s^2}\right) - \frac{1}{2}\left(-f_d + \sqrt{f_d^2 + \epsilon_s^2}\right)$$
///
/// Returns `(e_d, 1.0)` identically when `f_d <= 0.0` (including `R = 1` / deterministic targets)
/// or non-finite, and uses exact algebraic rationalization when `e_d - f_d < 0.0` or `-f_d < 0.0`
/// to prevent catastrophic floating-point cancellation.
#[inline]
#[must_use]
pub fn phi_ex_and_deriv(e_d: f64, f_d: f64, eps_s: f64) -> (f64, f64) {
    if !f_d.is_finite() || f_d <= 0.0 {
        return (e_d, 1.0);
    }
    let eps = eps_s.max(1.0e-18);
    let eps2 = eps * eps;
    let delta = e_d - f_d;
    let rad_d = delta.hypot(eps);
    let term_d = if delta >= 0.0 {
        0.5 * (delta + rad_d)
    } else {
        0.5 * eps2 / (rad_d - delta)
    };
    let rad_0 = f_d.hypot(eps);
    let term_0 = 0.5 * eps2 / (rad_0 + f_d);
    let val = term_d - term_0;
    let deriv = if rad_d > 0.0 {
        if delta >= 0.0 {
            0.5 * (1.0 + delta / rad_d)
        } else {
            0.5 * eps2 / (rad_d * (rad_d - delta))
        }
    } else {
        0.5
    };
    (val, deriv)
}

/// Scalar value convenience wrapper around [`phi_ex_and_deriv`].
#[inline]
#[must_use]
pub fn phi_ex(e_d: f64, f_d: f64, eps_s: f64) -> f64 {
    phi_ex_and_deriv(e_d, f_d, eps_s).0
}

/// Unit-matched squared repeatability guard floors $f_{d,\mathrm{sq}}$ and smoothing scales
/// $\epsilon_{s,\mathrm{sq},d}$ for all `12` dual UATT loss domains.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RepeatabilityDomainFloors {
    /// Squared repeatability floor $f_{d,\mathrm{sq}}$ matching `UattDomainRawLoss` units.
    pub f_sq: [f64; N_DUAL_DOMAINS],
    /// Smooth transition width $\epsilon_{s,\mathrm{sq},d}$ matching `UattDomainRawLoss` units.
    pub eps_s_sq: [f64; N_DUAL_DOMAINS],
}

impl Default for RepeatabilityDomainFloors {
    fn default() -> Self {
        Self::zero()
    }
}

impl RepeatabilityDomainFloors {
    /// Deterministic zero-floor configuration (`phi_ex` evaluates as exact identity).
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            f_sq: [0.0; N_DUAL_DOMAINS],
            eps_s_sq: ULTRA_PHI_EX_EPS_SQ,
        }
    }

    /// Derives unit-matched squared repeatability deadbands $f_{d,\mathrm{sq}}$ and smoothing widths
    /// $\epsilon_{s,\mathrm{sq},d}$ from `rep` and `cache` (`ADR-0029` §2.2).
    #[must_use]
    pub fn from_baseline_and_cache(rep: &RepeatabilityBaseline, cache: &UattLossCache) -> Self {
        let chi = PLUS_ONE_DB_SAFETY_LINEAR;
        let mut f_sq = [0.0_f64; N_DUAL_DOMAINS];
        let mut eps_s_sq = ULTRA_PHI_EX_EPS_SQ;

        // Domain 7 (`PhaseLock`) applies `phi_ex` per macro-region inside `eval_phase_lock_and_oob_vjp`.
        f_sq[UattDualDomain::PhaseLock as usize] = 0.0;

        // Domain 1 (`LtasErb`): cell-weighted mean of `(c_ln * chi * tone_zone_rep[b][z])^2`.
        let mut ltas_num = 0.0_f64;
        let mut ltas_den = 0.0_f64;
        let mut rba_num = 0.0_f64;
        let mut rba_den = 0.0_f64;
        let nb = cache.bands.len().min(N_ERB_BANDS);
        for b in 0..nb {
            let bc = &cache.bands[b];
            for z in 0..4 {
                let c = b * 4 + z;
                if cache.cell_counts[c] <= 0.0 {
                    continue;
                }
                let d_ln = C_LN * chi * rep.tone_zone_rep[b][z].max(0.0);
                let d_sq = d_ln * d_ln;
                let et = cache.cell_target_e[c];
                let nf = cache.cell_noise_e[c];
                let w_c = bc.w_snr * crate::losses::noise_floor::snr_weight(et, nf);
                ltas_num += w_c * d_sq;
                ltas_den += w_c;
                let e_c = et.max(0.0);
                rba_num += e_c * d_sq;
                rba_den += e_c;
            }
        }
        f_sq[UattDualDomain::LtasErb as usize] = if ltas_den > 1.0e-18 {
            ltas_num / ltas_den
        } else {
            0.0
        };
        f_sq[UattDualDomain::Rba as usize] = if rba_den > 1.0e-18 {
            rba_num / rba_den
        } else {
            0.0
        };

        // Domain 2a (`HarmFine`): `(c_ln * chi * harm_fine_rep)^2`.
        let h_ln = C_LN * chi * rep.harm_fine_rep.max(0.0);
        f_sq[UattDualDomain::HarmFine as usize] = h_ln * h_ln;

        // Domain 2b (`Skew5View`): `skew_gate * 0.5 * mean_v((chi * amp)^2 + (chi * slope)^2)`.
        let mut skew_sum = 0.0_f64;
        for v in 0..N_REGISTERS {
            let a = chi * rep.skew_amp_rep[v].max(0.0);
            let s = chi * rep.skew_slope_rep[v].max(0.0);
            skew_sum += 0.5 * (a * a + s * s);
        }
        f_sq[UattDualDomain::Skew5View as usize] =
            cache.skew_gate * (skew_sum / (N_REGISTERS as f64));
        eps_s_sq[UattDualDomain::Skew5View as usize] =
            cache.skew_gate * ULTRA_PHI_EX_EPS_SQ[UattDualDomain::Skew5View as usize];

        // Domain 3 (`DynEnv`): `0.85 * band_w_mean((c_ln * chi * dyn_band_rep)^2) + 0.075 * crest_sq`.
        let mut dyn_num = 0.0_f64;
        let mut dyn_den = 0.0_f64;
        for b in 0..nb {
            let w_b = cache.bands[b].w_snr;
            if w_b > 0.0 {
                let d_ln = C_LN * chi * rep.dyn_band_rep[b].max(0.0);
                dyn_num += w_b * d_ln * d_ln;
                dyn_den += w_b;
            }
        }
        let env_sq = if dyn_den > 1.0e-18 {
            dyn_num / dyn_den
        } else {
            0.0
        };
        let crest_ln = C_LN * chi * rep.crest_rep.max(0.0);
        let crest_sq = if cache.has_zone3 {
            0.075 * crest_ln * crest_ln
        } else {
            0.0
        };
        f_sq[UattDualDomain::DynEnv as usize] = 0.85 * env_sq + crest_sq;

        // Domain 4a/b (`ModAm`): `dB^2`, weighted across slow (`<= 16 Hz`) and rough (`> 16 Hz`) bins.
        let mut slow_w = 0.0_f64;
        let mut rough_w = 0.0_f64;
        for bc in &cache.bands {
            if bc.w_snr <= 0.0 || bc.k_mod_max == 0 {
                continue;
            }
            let df_m = bc.mod_df_hz;
            let inv_k = 1.0 / (bc.k_mod_max as f64);
            for k in 1..=bc.k_mod_max {
                if (k as f64) * df_m <= 16.0 {
                    slow_w += bc.w_snr * inv_k;
                } else {
                    rough_w += bc.w_snr * inv_k;
                }
            }
        }
        let tot_mod_w = slow_w + rough_w;
        if tot_mod_w > 1.0e-18 {
            let s_rep = chi * rep.am_slow_rep.max(0.0);
            let r_rep = chi * rep.am_rough_rep.max(0.0);
            f_sq[UattDualDomain::ModAm as usize] =
                (slow_w * s_rep * s_rep + rough_w * r_rep * r_rep) / tot_mod_w;
        }

        // Domain 4c (`Bispectrum`): `0.5 * (chi * am_bisp_rep)^2`.
        let bisp = chi * rep.am_bisp_rep.max(0.0);
        f_sq[UattDualDomain::Bispectrum as usize] = 0.5 * bisp * bisp;

        // Domain 5 (`FmSpin`): `0.6 * if_rep^2 + 0.4 * (chi * spin_2d_rep)^2`.
        let fm_cents = rep.fm_vib_rep.max(rep.fm_detune_rep).max(0.0);
        let if_rep = chi * (fm_cents / 4.0) * 0.15;
        let spin_rep = chi * rep.spin_2d_rep.max(0.0);
        f_sq[UattDualDomain::FmSpin as usize] = 0.6 * if_rep * if_rep + 0.4 * spin_rep * spin_rep;

        // Domain 6 (`Stereo`): `0.6 * (chi * ipd_rep)^2 + 0.4 * (c_ln * chi * ild_stat_rep)^2`.
        let ipd = chi * rep.ipd_rep.max(0.0);
        let ild = C_LN * chi * rep.ild_stat_rep.max(0.0);
        f_sq[UattDualDomain::Stereo as usize] = 0.6 * ipd * ipd + 0.4 * ild * ild;

        // `#3 EnvOT`: `(c_ln * chi * env_repeat_db)^2`.
        let env_ot = C_LN * chi * rep.env_repeat_db.max(0.0);
        f_sq[UattDualDomain::EnvOt as usize] = env_ot * env_ot;

        // Domain 8 (`Oob`): noise floor already embedded in `glob_bin_noise + ext_noise_bin`.
        f_sq[UattDualDomain::Oob as usize] = 0.0;

        let _ = RBA_CELLS;
        Self { f_sq, eps_s_sq }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_phi_ex_exact_zero_identity_cancellation_safety_and_central_fd() {
        // Exact bit-for-bit identity when f_d <= 0.0 or non-finite.
        for f_bad in [-1.0_f64, -0.0, 0.0, f64::NAN, f64::INFINITY] {
            let (v, d) = phi_ex_and_deriv(0.123_456, f_bad, 1.0e-4);
            assert_eq!(v, 0.123_456);
            assert_eq!(d, 1.0);
            assert_eq!(phi_ex(0.123_456, f_bad, 1.0e-4), 0.123_456);
        }

        // Exact zero anchor at e_d == 0.0 even under tiny eps_s and large f_d (no cancellation).
        for (f_d, eps_s) in [(0.05, 1.0e-4), (10.0, 1.0e-7), (1.0e-3, 1.0e-12)] {
            let (v0, d0) = phi_ex_and_deriv(0.0, f_d, eps_s);
            assert!(v0.abs() < 1.0e-15, "phi_ex(0, {f_d}, {eps_s}) = {v0}");
            assert!((0.0..1.0e-6).contains(&d0), "deriv(0)={d0}");
        }

        // Central finite difference across below-floor, knee, and above-floor regimes.
        let f_d = 0.08_f64;
        let eps_s = 2.0e-3_f64;
        let h = 1.0e-7_f64;
        for e_d in [0.0, 0.02, 0.078, 0.08, 0.082, 0.35, 0.80] {
            let (v, d) = phi_ex_and_deriv(e_d, f_d, eps_s);
            assert!(v.is_finite() && v >= -1.0e-16);
            let vp = phi_ex(e_d + h, f_d, eps_s);
            let vm = phi_ex(e_d - h, f_d, eps_s);
            let fd = (vp - vm) / (2.0 * h);
            let denom = d.abs().max(fd.abs()).max(1.0e-9);
            let rel = (d - fd).abs() / denom;
            assert!(
                rel < 1.0e-8,
                "phi_ex FD mismatch at e_d={e_d}: ana={d}, fd={fd}, rel={rel}"
            );
        }
    }
}
