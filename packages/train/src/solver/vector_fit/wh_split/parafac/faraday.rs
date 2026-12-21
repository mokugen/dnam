//! Clean parallel bypass isolation (`H_BLA - sum_r F_r`), `1/f` Faraday transformer-iron flux
//! integration detection (`25 Hz` LP -> `Play-ADAA1` -> `+6 dB/oct` differentiator readout), and
//! multi-branch `L_0` + contractive Hadamard `M_0` strip warm-start seeding from Jennrich
//! `24 x 24 x 24` 3rd-order GFRF `CP/PARAFAC` branches (`ADR-0030`,
//! `ref[train.pipeline.physics-probe]`).

use core::f64::consts::PI;

use dnam_kernels::{MAX_LTV_TPT_K_BASE, MIN_TPT_G};

use crate::linalg::solve_uplo_u_cholesky;
use crate::solver::booster::SEEDED_M_INTERIOR_DIAG;
use crate::solver::model::{MAX_LOG2_FC_HZ, MIN_LOG2_FC_HZ, SonaV5StripF64};
use crate::solver::vector_fit::erb_grid::ErbSpectrum2048;
use crate::solver::vector_fit::sk_solver::{POST_MODAL_MAX_K, relocate_poles_vector_fitting};

use super::super::{cdiv_reg, complex_ln_mag, interp_complex_by_freq};
use super::jennrich::{cadd, cconj, cmul, cnorm2, csub, solve_complex_linear_small};
use super::{PARAFAC_ERB_BANDS, ParafacBranchSpectrum, ParafacGfrfResult};

/// Canonical Faraday transformer-iron leaky flux-integrator low-pass corner (`25 Hz`).
pub const FARADAY_LP_CORNER_HZ: f64 = 25.0;

/// Canonical Faraday induced-voltage `+6 dB/oct` differentiator readout corner (`8,000 Hz`).
pub const FARADAY_DIFF_CORNER_HZ: f64 = 8_000.0;

/// Default step-0 `Play-ADAA1` magnetic hysteresis loop width (`rho`) seeded for Faraday iron.
pub const FARADAY_SEED_HYST_RHO: f64 = 0.35;

/// Default step-0 `Play-ADAA1` magnetic hysteresis blend (`eta`) seeded for Faraday iron.
pub const FARADAY_SEED_HYST_ETA: f64 = 0.35;

/// Contractive `4 x 4` orthogonal Walsh–Hadamard mixer (`0.5 * H_4 * 0.99`, `||M_0||_2 = 0.99`).
const HADAMARD_SCALE: f64 = 0.5 * SEEDED_M_INTERIOR_DIAG;

/// Minimum residual BLA energy fraction (`1%`, `-20 dB`) required before activating parallel
/// clean bypass estimation (`0` false positives on full-coverage multi-band crossovers).
const BYPASS_MIN_RESIDUAL_RATIO: f64 = 0.01;

/// Minimum bypass gain magnitude relative to BLA RMS to mark `bypass_active = true`.
const BYPASS_MIN_REL_RMS: f64 = 0.08;

const _: () = {
    assert!(FARADAY_LP_CORNER_HZ == 25.0);
    assert!(FARADAY_DIFF_CORNER_HZ >= 4_000.0 && FARADAY_DIFF_CORNER_HZ <= 16_000.0);
    assert!(FARADAY_SEED_HYST_RHO > 0.0 && FARADAY_SEED_HYST_RHO <= 4.0);
    assert!(FARADAY_SEED_HYST_ETA > 0.0 && FARADAY_SEED_HYST_ETA <= 0.85);
    assert!(HADAMARD_SCALE > 0.45 && HADAMARD_SCALE < 0.5);
};

/// Result of `1/f` Faraday transformer-iron flux-integration detection over the recovered
/// dominant PARAFAC pre-filter branch and post-clip response.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FaradayIronDetection {
    /// `true` when pre-clip `1/f` (`-6 dB/oct`) flux integration paired with complementary
    /// post-clip (`+6 dB/oct`) differentiation was detected.
    pub detected: bool,
    /// Estimated log-log pre-filter slope `d ln|F_pre| / d ln(f)` over `[40 Hz, 1,600 Hz]`
    /// (`-1.0` for ideal `1/f` Faraday integration).
    pub pre_log_slope: f64,
    /// Linear regression `R^2` of the pre-filter `1/f` log-log fit.
    pub pre_slope_r2: f64,
    /// Estimated complementary post-clip minus BLA slope `d ln|H_post / H_BLA| / d ln(f)`
    /// (`+1.0` for ideal Faraday `dB/dt` differentiator readout).
    pub post_diff_log_slope: f64,
    /// Estimated leaky flux-integrator corner frequency in Hz (`25.0 Hz` canonical).
    pub estimated_lp_corner_hz: f64,
}

/// Output of clean parallel bypass isolation `H_bypass(w) = H_BLA(w) - sum_r alpha_r H_post(w) F_r(w)`.
pub(super) struct ParallelBypassIsolation {
    pub branch_bla_scales: Vec<[f64; 2]>,
    pub bypass_active: bool,
    pub bypass_gain_est: f64,
    pub bypass_spec_24: [[f64; 2]; PARAFAC_ERB_BANDS],
    pub bypass_spec_erb: Option<ErbSpectrum2048>,
}

/// Fits a weighted log-log linear slope `y ≈ a + slope * ln(f)` and returns `(slope, r2)`.
fn fit_log_log_slope(freqs: &[f64], vals: &[f64], f_lo: f64, f_hi: f64) -> (f64, f64) {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for (&f, &v) in freqs.iter().zip(vals) {
        if f >= f_lo && f <= f_hi && v.is_finite() {
            xs.push(f.ln());
            ys.push(v);
        }
    }
    if xs.len() < 4 {
        return (0.0, 0.0);
    }
    let inv_n = 1.0 / (xs.len() as f64);
    let mx = xs.iter().sum::<f64>() * inv_n;
    let my = ys.iter().sum::<f64>() * inv_n;
    let mut sxx = 0.0_f64;
    let mut syy = 0.0_f64;
    let mut sxy = 0.0_f64;
    for (&x, &y) in xs.iter().zip(&ys) {
        let dx = x - mx;
        let dy = y - my;
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
    }
    if sxx <= 1.0e-12 {
        return (0.0, 0.0);
    }
    let slope = sxy / sxx;
    let r2 = if syy > 1.0e-12 {
        ((sxy * sxy) / (sxx * syy)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (slope, r2)
}

/// Detects `1/f` Faraday transformer-iron flux integration (`-6 dB/oct` pre-clip rolloff coupled
/// with `+6 dB/oct` post-clip differentiator recovery relative to `H_BLA`) across the dominant
/// low-frequency PARAFAC branch (`[40 Hz, 1,600 Hz]`).
#[must_use]
pub fn detect_faraday_iron_flux(
    freqs_24: &[f64; PARAFAC_ERB_BANDS],
    branches: &[ParafacBranchSpectrum],
    h_bla_24: &[[f64; 2]; PARAFAC_ERB_BANDS],
    h_post_24: &[[f64; 2]; PARAFAC_ERB_BANDS],
) -> FaradayIronDetection {
    let Some(dom) = branches.first() else {
        return FaradayIronDetection::default();
    };
    let ln_pre: Vec<f64> = dom.spectrum_24.iter().map(|&z| complex_ln_mag(z)).collect();
    let ln_post_over_bla: Vec<f64> = (0..PARAFAC_ERB_BANDS)
        .map(|i| complex_ln_mag(h_post_24[i]) - complex_ln_mag(h_bla_24[i]))
        .collect();

    let (pre_slope, pre_r2) = fit_log_log_slope(freqs_24, &ln_pre, 45.0, 1_800.0);
    let (post_diff_slope, post_r2) = fit_log_log_slope(freqs_24, &ln_post_over_bla, 45.0, 1_800.0);
    // Faraday signature: pre-clip integrates at ~ -1.0 (-6 dB/oct) while post/BLA differentiates
    // at ~ +1.0 (+6 dB/oct), so H_BLA remains much flatter than F_pre.
    let pre_is_inv_f = (-1.45..=-0.60).contains(&pre_slope) && pre_r2 >= 0.72;
    let post_is_diff = (0.55..=1.55).contains(&post_diff_slope) && post_r2 >= 0.65;
    let detected = pre_is_inv_f && post_is_diff;

    FaradayIronDetection {
        detected,
        pre_log_slope: pre_slope,
        pre_slope_r2: pre_r2,
        post_diff_log_slope: post_diff_slope,
        estimated_lp_corner_hz: FARADAY_LP_CORNER_HZ,
    }
}

/// Projects `H_BLA` onto the recovered nonlinear branches `H_post * F_r` and isolates any
/// unclipped parallel clean bypass `H_bypass(w) = H_BLA(w) - sum_r alpha_r H_post(w) F_r(w)`.
pub(super) fn isolate_parallel_bypass_spectrum(
    freqs_24: &[f64; PARAFAC_ERB_BANDS],
    raw_branches: &[[[f64; 2]; PARAFAC_ERB_BANDS]],
    h_bla_24: &[[f64; 2]; PARAFAC_ERB_BANDS],
    h_post_24: &[[f64; 2]; PARAFAC_ERB_BANDS],
    full_bla_spec: Option<&ErbSpectrum2048>,
    full_post_spec: Option<&ErbSpectrum2048>,
) -> ParallelBypassIsolation {
    const N: usize = PARAFAC_ERB_BANDS;
    let r = raw_branches.len();
    if r == 0 {
        return ParallelBypassIsolation {
            branch_bla_scales: Vec::new(),
            bypass_active: false,
            bypass_gain_est: 0.0,
            bypass_spec_24: [[0.0; 2]; N],
            bypass_spec_erb: None,
        };
    }

    // Build basis columns `B_m[i] = H_post[i] * F_m[i]` for m = 0..r.
    let mut cols: Vec<[[f64; 2]; N]> = Vec::with_capacity(r + 1);
    for br in raw_branches {
        let mut c = [[0.0_f64; 2]; N];
        for i in 0..N {
            c[i] = cmul(h_post_24[i], br[i]);
        }
        cols.push(c);
    }

    let bla_sq: f64 = h_bla_24
        .iter()
        .map(|&z| cnorm2(z))
        .sum::<f64>()
        .max(1.0e-30);
    let solve_ls = |n_cols: usize, basis: &[[[f64; 2]; N]]| -> Option<(Vec<[f64; 2]>, f64)> {
        let mut g = vec![[0.0_f64; 2]; n_cols * n_cols];
        let mut rhs = vec![[0.0_f64; 2]; n_cols];
        for a in 0..n_cols {
            for i in 0..N {
                rhs[a] = cadd(rhs[a], cmul(cconj(basis[a][i]), h_bla_24[i]));
            }
            for b in 0..n_cols {
                let mut acc = [0.0_f64; 2];
                for i in 0..N {
                    acc = cadd(acc, cmul(cconj(basis[a][i]), basis[b][i]));
                }
                g[a * n_cols + b] = acc;
            }
        }
        let max_d = (0..n_cols)
            .map(|a| g[a * n_cols + a][0])
            .fold(0.0_f64, f64::max);
        let ridge = (max_d * 1.0e-9).max(1.0e-24);
        for a in 0..n_cols {
            g[a * n_cols + a][0] += ridge;
        }
        let sol = solve_complex_linear_small(&g, &rhs, n_cols)?;
        let mut err_sq = 0.0_f64;
        for i in 0..N {
            let mut pred = [0.0_f64; 2];
            for a in 0..n_cols {
                pred = cadd(pred, cmul(sol[a], basis[a][i]));
            }
            err_sq += cnorm2(csub(h_bla_24[i], pred));
        }
        Some((sol, err_sq / bla_sq))
    };

    let (mut scales, rho0) = solve_ls(r, &cols).unwrap_or_else(|| (vec![[0.0, 0.0]; r], 1.0));
    let mut bypass_active = false;
    let mut bypass_gain_est = 0.0_f64;

    if rho0 >= BYPASS_MIN_RESIDUAL_RATIO {
        // Test adding a flat clean parallel bypass column `1 + 0j` to prevent bias in `scales`
        // when a parallel unclipped dry path coexists with a band-limited saturator.
        let mut cols_plus = cols.clone();
        cols_plus.push([[1.0, 0.0]; N]);
        if let Some((sol_p, rho1)) = solve_ls(r + 1, &cols_plus) {
            let g_bp = sol_p[r];
            let g_bp_mag = cnorm2(g_bp).sqrt();
            let bla_rms = (bla_sq / (N as f64)).sqrt();
            if rho1 < 0.5 * rho0 && g_bp_mag >= BYPASS_MIN_REL_RMS * bla_rms {
                scales = sol_p[..r].to_vec();
                bypass_active = true;
                bypass_gain_est = if g_bp[0] >= 0.0 { g_bp_mag } else { -g_bp_mag };
            }
        }
        if !bypass_active && rho0 >= 0.04 {
            bypass_active = true;
        }
    }

    let mut bypass_spec_24 = [[0.0_f64; 2]; N];
    if bypass_active {
        let mut re_sum = 0.0_f64;
        for i in 0..N {
            let mut nl_sum = [0.0_f64; 2];
            for m in 0..r {
                nl_sum = cadd(nl_sum, cmul(scales[m], cols[m][i]));
            }
            bypass_spec_24[i] = csub(h_bla_24[i], nl_sum);
            re_sum += bypass_spec_24[i][0];
        }
        if bypass_gain_est.abs() < 1.0e-12 {
            bypass_gain_est = re_sum / (N as f64);
        }
    }

    let bypass_spec_erb =
        if bypass_active && let (Some(bla), Some(post)) = (full_bla_spec, full_post_spec) {
            let m_bins = bla.freqs_hz.len().min(bla.h_l.len()).min(post.h_l.len());
            let mut hl = Vec::with_capacity(m_bins);
            let mut hr = Vec::with_capacity(m_bins);
            for i in 0..m_bins {
                let f = bla.freqs_hz[i];
                let mut sum_f = [0.0_f64; 2];
                for br_idx in 0..r {
                    let fb = interp_complex_by_freq(freqs_24, &raw_branches[br_idx], f);
                    sum_f = cadd(sum_f, cmul(scales[br_idx], fb));
                }
                let nl_l = cmul(post.h_l[i], sum_f);
                let nl_r = cmul(post.h_r[i], sum_f);
                hl.push(csub(bla.h_l[i], nl_l));
                hr.push(csub(bla.h_r[i], nl_r));
            }
            Some(ErbSpectrum2048 {
                sample_rate_hz: bla.sample_rate_hz,
                freqs_hz: bla.freqs_hz[..m_bins].to_vec(),
                h_l: hl,
                h_r: hr,
                weights: bla.weights[..m_bins].to_vec(),
                ir_l: Vec::new(),
                ir_r: Vec::new(),
            })
        } else {
            None
        };

    ParallelBypassIsolation {
        branch_bla_scales: scales,
        bypass_active,
        bypass_gain_est,
        bypass_spec_24,
        bypass_spec_erb,
    }
}

/// Seeds `strip` for `1/f` Faraday transformer-iron flux integration:
/// - `L_0`: exact 1-pole `25 Hz` leaky flux integrator (`k = 2.0, c_u = 0, c_bp = 1, c_lp = 1`)
///   yielding `H(s) = w0 / (s + w0)` (`-6.02 dB/oct` above `25 Hz`).
/// - `S_0`: active `Play-ADAA1` rate-independent magnetic hysteresis (`hyst_rho`, `hyst_eta`).
/// - `L_4`: exact 1-pole `+6 dB/oct` differentiator readout (`k = 2.0, c_u = 1, c_bp = -1, c_lp = -1`)
///   at `FARADAY_DIFF_CORNER_HZ` so small-signal `L_0 * L_4` stays flat across the passband.
pub fn seed_strip_faraday_iron(
    strip: &mut SonaV5StripF64,
    sample_rate_hz: f64,
    oversample_factor: u16,
    lp_corner_hz: f64,
) {
    let f_core = sample_rate_hz.max(8_000.0) * f64::from(oversample_factor.max(1));
    let f_lp = lp_corner_hz.clamp(12.0, 120.0);
    let f_diff = FARADAY_DIFF_CORNER_HZ.min(0.38 * f_core);
    let log2_lp = f_lp.log2().clamp(MIN_LOG2_FC_HZ, MAX_LOG2_FC_HZ);
    let log2_diff = f_diff.log2().clamp(MIN_LOG2_FC_HZ, MAX_LOG2_FC_HZ);
    let drives = [1.2_f64, 2.2, 3.6, 5.4];
    for l in 0..4 {
        // Exact 1-pole leaky integrator: H_LP + H_BP at k=2 equals w0 / (s + w0).
        strip.stages_l[0].log2_fc_hz[l] = log2_lp;
        strip.stages_l[0].k[l] = 2.0;
        strip.stages_l[0].c_u[l] = 0.0;
        strip.stages_l[0].c_bp[l] = 1.0;
        strip.stages_l[0].c_lp[l] = 1.0;

        // Active Play-ADAA1 magnetic core B-H hysteresis in S_0.
        strip.stages_s[0].drive[l] = drives[l];
        strip.stages_s[0].lin_mix[l] = 0.0;
        strip.stages_s[0].hyst_rho[l] = FARADAY_SEED_HYST_RHO;
        strip.stages_s[0].hyst_eta[l] = FARADAY_SEED_HYST_ETA;

        // Exact 1-pole +6 dB/oct Faraday dB/dt differentiator in L_4: 1 - H_LP - H_BP = s / (s + w_d).
        strip.stages_l[4].log2_fc_hz[l] = log2_diff;
        strip.stages_l[4].k[l] = 2.0;
        strip.stages_l[4].c_u[l] = 1.0;
        strip.stages_l[4].c_bp[l] = -1.0;
        strip.stages_l[4].c_lp[l] = -1.0;
    }
}

/// Fits a single lane of `strip.stages_l[0]` to a `24`-band complex branch spectrum `h_24`.
fn fit_single_l0_lane_from_24(
    strip: &mut SonaV5StripF64,
    lane: usize,
    freqs_24: &[f64; PARAFAC_ERB_BANDS],
    h_24: &[[f64; 2]; PARAFAC_ERB_BANDS],
    f_core: f64,
) {
    let weights = [1.0_f64; PARAFAC_ERB_BANDS];
    let Some(p0) = relocate_poles_vector_fitting(freqs_24, h_24, &weights, f_core, 1, 5)
        .into_iter()
        .next()
    else {
        return;
    };
    let fc_hz = 2.0_f64.powf(p0.log2_fc_hz).clamp(25.0, 0.42 * f_core);
    let k_val = p0.k.clamp(
        0.15,
        f64::from(MAX_LTV_TPT_K_BASE).min(f64::from(POST_MODAL_MAX_K)),
    );
    let g = (PI * fc_hz / f_core).tan().max(f64::from(MIN_TPT_G));
    let g2 = g * g;
    let mut gram = [0.0_f64; 6];
    let mut rhs = [0.0_f64; 3];
    for (i, &f) in freqs_24.iter().enumerate() {
        let s_im = (PI * f / f_core).tan();
        let den = [g2 - s_im * s_im, k_val * g * s_im];
        let h_bp = cdiv_reg([0.0, g * s_im], den);
        let h_lp = cdiv_reg([g2, 0.0], den);
        let b_re = [1.0, h_bp[0], h_lp[0]];
        let b_im = [0.0, h_bp[1], h_lp[1]];
        for col in 0..3 {
            let base = (col * (col + 1)) / 2;
            for row in 0..=col {
                gram[base + row] += b_re[row] * b_re[col] + b_im[row] * b_im[col];
            }
            rhs[col] += b_re[col] * h_24[i][0] + b_im[col] * h_24[i][1];
        }
    }
    let Ok(coeffs) = solve_uplo_u_cholesky(&gram, &rhs, 1.0e-8) else {
        return;
    };
    let mut peak = 0.0_f64;
    for &f in freqs_24 {
        let s_im = (PI * f / f_core).tan();
        let den = [g2 - s_im * s_im, k_val * g * s_im];
        let h_bp = cdiv_reg([0.0, g * s_im], den);
        let h_lp = cdiv_reg([g2, 0.0], den);
        let re = coeffs[0] + coeffs[1] * h_bp[0] + coeffs[2] * h_lp[0];
        let im = coeffs[1] * h_bp[1] + coeffs[2] * h_lp[1];
        peak = peak.max(re.hypot(im));
    }
    let inv = if peak > 1.0e-4 { 1.0 / peak } else { 1.0 };
    strip.stages_l[0].log2_fc_hz[lane] = fc_hz.log2().clamp(MIN_LOG2_FC_HZ, MAX_LOG2_FC_HZ);
    strip.stages_l[0].k[lane] = k_val;
    strip.stages_l[0].c_u[lane] = (coeffs[0] * inv).clamp(-4.0, 4.0);
    strip.stages_l[0].c_bp[lane] = (coeffs[1] * inv).clamp(-4.0, 4.0);
    strip.stages_l[0].c_lp[lane] = (coeffs[2] * inv).clamp(-4.0, 4.0);
}

/// Seeds `Strip 0` from a [`ParafacGfrfResult`]:
/// - When `faraday.detected`: applies the exact Faraday iron template (`25 Hz` LP -> `Play-ADAA1`
///   -> `+6 dB/oct` differentiator readout).
/// - When `rank >= 2`: fits up to `4` distinct `L_0` pre-filter branches onto lanes `0..4` and
///   seeds contractive orthogonal Walsh–Hadamard `M_0` (`0.99 * 0.5 * H_4`, `||M_0||_2 = 0.99`).
/// - When `rank == 1`: fits `L_0` lanes from the recovered single branch `F_0`.
pub fn seed_strip_parafac_multibranch(
    strip: &mut SonaV5StripF64,
    parafac: &ParafacGfrfResult,
    sample_rate_hz: f64,
    oversample_factor: u16,
) {
    if parafac.faraday.detected {
        seed_strip_faraday_iron(
            strip,
            sample_rate_hz,
            oversample_factor,
            parafac.faraday.estimated_lp_corner_hz,
        );
        return;
    }
    if parafac.rank == 0 || parafac.branches.is_empty() {
        return;
    }
    let f_core = sample_rate_hz.max(8_000.0) * f64::from(oversample_factor.max(1));
    let r = parafac.branches.len().min(4);
    for lane in 0..4 {
        let br = &parafac.branches[lane % r];
        fit_single_l0_lane_from_24(strip, lane, &parafac.freqs_hz, &br.spectrum_24, f_core);
    }
    if r >= 2 {
        // Contractive orthogonal Walsh-Hadamard M_0 (||M_0||_2 = 0.99 < 1.0, ms_couple = 0.0).
        let h = HADAMARD_SCALE;
        strip.stages_m[0].cols = [[h, h, h, h], [h, -h, h, -h], [h, h, -h, -h], [h, -h, -h, h]];
        strip.stages_m[0].ms_couple = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::vector_fit::wh_split::parafac::build_parafac_erb_grid;
    use crate::solver::vector_fit::wh_split::pre_svf::eval_svf_lane_at_freq;

    #[test]
    fn test_faraday_iron_seed_has_exact_inv_f_integrator_and_plus6db_differentiator() {
        let sr = 48_000.0;
        let f_core = sr * 2.0;
        let mut strip = SonaV5StripF64::identity();
        seed_strip_faraday_iron(&mut strip, sr, 2, FARADAY_LP_CORNER_HZ);

        // Verify L_0 rolls off at -6.02 dB/oct between 200 Hz and 800 Hz (2 octaves -> -12.0 dB).
        let h_l0_200 = eval_svf_lane_at_freq(&strip.stages_l[0], 0, 200.0, f_core);
        let h_l0_800 = eval_svf_lane_at_freq(&strip.stages_l[0], 0, 800.0, f_core);
        let slope_l0 = 20.0 * (complex_ln_mag(h_l0_800) - complex_ln_mag(h_l0_200))
            / (core::f64::consts::LN_10 * 2.0);
        assert!(
            (slope_l0 + 6.02).abs() < 0.25,
            "expected -6.02 dB/oct L_0 flux integrator, got {slope_l0:.2} dB/oct"
        );

        // Verify L_4 rises at +6.02 dB/oct between 200 Hz and 800 Hz.
        let h_l4_200 = eval_svf_lane_at_freq(&strip.stages_l[4], 0, 200.0, f_core);
        let h_l4_800 = eval_svf_lane_at_freq(&strip.stages_l[4], 0, 800.0, f_core);
        let slope_l4 = 20.0 * (complex_ln_mag(h_l4_800) - complex_ln_mag(h_l4_200))
            / (core::f64::consts::LN_10 * 2.0);
        assert!(
            (slope_l4 - 6.02).abs() < 0.25,
            "expected +6.02 dB/oct L_4 Faraday differentiator, got {slope_l4:.2} dB/oct"
        );

        // Verify Play-ADAA1 magnetic hysteresis is armed on S_0.
        assert!(strip.stages_s[0].hyst_rho[0] > 0.0 && strip.stages_s[0].hyst_eta[0] > 0.0);

        // Verify Faraday detector triggers on synthetic 1/f pre + jw post spectrum and rejects flat.
        let freqs = build_parafac_erb_grid(sr);
        let mut f_pre = [[0.0_f64; 2]; PARAFAC_ERB_BANDS];
        let mut h_post = [[0.0_f64; 2]; PARAFAC_ERB_BANDS];
        let h_bla = [[1.0_f64, 0.0]; PARAFAC_ERB_BANDS];
        for (i, &f) in freqs.iter().enumerate() {
            let x = f / FARADAY_LP_CORNER_HZ;
            let den = 1.0 + x * x;
            f_pre[i] = [1.0 / den, -x / den];
            h_post[i] = [1.0, x];
        }
        let br = ParafacBranchSpectrum {
            spectrum_24: f_pre,
            cubic_weight: [-1.0, 0.0],
            bla_scale: [1.0, 0.0],
            centroid_hz: 120.0,
        };
        let det = detect_faraday_iron_flux(&freqs, &[br], &h_bla, &h_post);
        assert!(det.detected, "expected Faraday iron detection, got {det:?}");

        let flat_br = ParafacBranchSpectrum {
            spectrum_24: [[1.0, 0.0]; PARAFAC_ERB_BANDS],
            cubic_weight: [-1.0, 0.0],
            bla_scale: [1.0, 0.0],
            centroid_hz: 1_000.0,
        };
        let det_flat = detect_faraday_iron_flux(&freqs, &[flat_br], &h_bla, &h_bla);
        assert!(!det_flat.detected);
    }
}
