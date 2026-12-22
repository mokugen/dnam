//! Residual ERB peak seeding, multi-stage strip topology initialization, and mode-matched
//! `Master 4x` (`HB63 + z^-1@2x + HB23 + Box2`, `REQ-5.5`) `VarPro` readout projection & dual-mode
//! UATT evaluation helpers for the Constructive Strip Booster (`ADR-0030`,
//! `ref[train.pipeline.joint-qat-monotone-and-stat]`).

mod dual_mode;
mod dynamic_d;
mod harmonic_s;
mod ltv_ridge;
mod spec_probe;
mod stagger_d;

use core::f64::consts::{PI, TAU};

pub use dual_mode::{
    H_DIFF_DEFAULT_REL_WEIGHT, H_DIFF_NUM_BINS, build_analytical_h_diff_gram_uplo_u,
    solve_h_diff_regularized_varpro_readout,
};
pub(crate) use dual_mode::{
    build_aligned_master4x_uatt_evaluator, dual_mode_score, eval_master4x_aligned_uatt,
    eval_master4x_aligned_uatt_and_rms,
};
pub(super) use dual_mode::{
    dual_mode_score_with_rms_guard, eval_small_signal_live_master_parity_db, signal_rms_db_slice,
    solve_dual_mode_varpro_readout_bundle,
};
pub(in crate::solver::booster) use dynamic_d::stimulus_has_dynamic_level_spread;
pub use dynamic_d::{
    DYNAMIC_VARPRO_ACTIVE_QUANTILE_MARGIN_OCT, DYNAMIC_VARPRO_GATE_MAX_PEAK_OCT,
    DYNAMIC_VARPRO_INTRA_CELL_STAGGER, DYNAMIC_VARPRO_MIN_GAIN_SHIFT_DB,
    DYNAMIC_VARPRO_SADDLE_BREAKER_SLOPE, DYNAMIC_VARPRO_SERIES_TAU_ATK_S,
    DYNAMIC_VARPRO_SERIES_TAU_REL_S, DYNAMIC_VARPRO_SERIES_TAU_S, DYNAMIC_VARPRO_THETA_QUANTILES,
    DynamicGateDiagnostics, DynamicVarProConfig, DynamicVarProResult,
    HarmonicThenDynamicSeedResult, evaluate_dynamic_varpro_gate,
    seed_model_harmonic_then_dynamic_varpro, seed_strip_dynamic_varpro,
};
pub use harmonic_s::{
    HARMONIC_VARPRO_HPF_HZ, HARMONIC_VARPRO_HYST_MAX_SSE_RATIO, HARMONIC_VARPRO_HYST_MIN_ETA,
    HARMONIC_VARPRO_NL_ACTIVE_FLOOR, HARMONIC_VARPRO_WF_RANK_FLOOR, HarmonicVarProConfig,
    HarmonicVarProLaneSeed, build_shape_s_basis_columns, build_shape_s_hysteretic_basis_columns,
    seed_strip_harmonic_varpro, solve_shape_s_harmonic_varpro_lane,
};
pub use ltv_ridge::{
    LTV_RIDGE_FFT_LEN, LTV_RIDGE_MAX_FRAMES, LTV_RIDGE_MIN_EXCURSION_OCT, LTV_RIDGE_MIN_R2,
    LTV_RIDGE_MIN_SPREAD_EXCURSION_OCT, LTV_RIDGE_MIN_SPREAD_R2, LtvCentroidRidgeConfig,
    LtvCentroidRidgeResult, estimate_ltv_centroid_ridge, seed_strip_ltv_centroid_ridge,
};
pub(super) use spec_probe::{
    apply_post_modal_fit_for_model, apply_post_modal_fit_to_model, spec_has_narrowband_resonance,
};
pub use stagger_d::{
    SEEDED_M_INTERIOR_DIAG, STAGGERED_D_DEFAULT_KNEE, STAGGERED_D_DEFAULT_L_SCALE,
    STAGGERED_D_DEFAULT_THETA_LIN, STAGGERED_D_TAU_ATK_INV_HZ, STAGGERED_D_TAU_ATK_SECONDS,
    STAGGERED_D_TAU_INV_HZ, STAGGERED_D_TAU_REL_INV_HZ, STAGGERED_D_TAU_REL_SECONDS,
    STAGGERED_D_TAU_SECONDS, seed_staggered_dynamic_stage, seed_strip_staggered_m_and_d,
};

use dnam_kernels::{OS_RATE_THRESH_192K_352K8_HZ, SONA_V5_FEATURES_PER_STRIP};
use dnam_vm::Tier;
use dnam_vm::bin::{DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT};

use crate::error::TrainError;
use crate::losses::fft::Radix2FftPlan;
use crate::perceptual::erblet::{N_ERB_BANDS, erb_to_hz};
use crate::solver::eval::hb31::{CORE_PDC_BYPASS_1X, CORE_PDC_LIVE_2X};
use crate::solver::eval::{SonaV5EvalConfig, eval_v5_model_forward};
use crate::solver::model::{SonaV5ModelF64, SonaV5StripF64, StereoTrainingPairs};
use crate::solver::vector_fit::{
    ErbSpectrum2048, ErbVectorFitResult, WienerHammersteinSplitInput, WienerHammersteinSplitResult,
    factorize_wiener_hammerstein_spectra, hz_to_erb,
};

use super::wire_snap::{set_strip_unity_passthrough, snap_tier_to_exact_wire};

/// Finds the top `4` ERB-band spectral peak frequencies (Hz) of the exact wire residual
/// $r_t = y - \hat{y}_{t-1,\text{wire}}$ to seed new strips' `L_0` pre-filters cleanly.
#[must_use]
pub fn find_top_erb_residual_peaks(
    res_l: &[f64],
    res_r: &[f64],
    sample_rate_hz: f64,
    warmup: usize,
) -> [f64; 4] {
    let fallback = [220.0_f64, 720.0, 2_100.0, 5_400.0];
    let n_total = res_l.len().min(res_r.len());
    let w_start = warmup.min(n_total);
    let n_act = n_total.saturating_sub(w_start);
    if n_act < 64 {
        return fallback;
    }
    let n_fft = n_act.next_power_of_two().clamp(256, 16_384);
    let Ok(plan) = Radix2FftPlan::new(n_fft) else {
        return fallback;
    };
    let len_use = n_act.min(n_fft);
    let mut re = vec![0.0_f64; n_fft];
    let mut im = vec![0.0_f64; n_fft];
    re[..len_use].copy_from_slice(&res_l[w_start..w_start + len_use]);
    im[..len_use].copy_from_slice(&res_r[w_start..w_start + len_use]);
    plan.fft_in_place(&mut re, &mut im);

    let df = sample_rate_hz / (n_fft as f64);
    let f_hi = 16_000.0_f64.min(0.45 * sample_rate_hz);
    let erb_lo = hz_to_erb(50.0);
    let erb_hi = hz_to_erb(f_hi.max(1_000.0));
    let erb_step = (erb_hi - erb_lo) / ((N_ERB_BANDS - 1) as f64);
    let mut band_e = [0.0_f64; N_ERB_BANDS];
    let half = n_fft / 2;
    for k in 1..half {
        let f = (k as f64) * df;
        if f < 40.0 || f > f_hi {
            continue;
        }
        let km = n_fft - k;
        let xl_r = 0.5 * (re[k] + re[km]);
        let xl_i = 0.5 * (im[k] - im[km]);
        let xr_r = 0.5 * (im[k] + im[km]);
        let xr_i = 0.5 * (re[km] - re[k]);
        let p = xl_r * xl_r + xl_i * xl_i + xr_r * xr_r + xr_i * xr_i;
        let b = (((hz_to_erb(f) - erb_lo) / erb_step).round() as isize)
            .clamp(0, (N_ERB_BANDS - 1) as isize) as usize;
        band_e[b] += p;
    }

    let mut ranked: Vec<(usize, f64)> = band_e.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

    // Greedily pick 4 well-separated ERB peaks (>= 3 ERB bands apart).
    let mut chosen: Vec<usize> = Vec::with_capacity(4);
    for (b, e) in ranked {
        if e <= 0.0 {
            continue;
        }
        if chosen.iter().all(|&cb| cb.abs_diff(b) >= 3) {
            chosen.push(b);
            if chosen.len() == 4 {
                break;
            }
        }
    }
    let mut out = fallback;
    for (i, &b) in chosen.iter().enumerate() {
        let fc = erb_to_hz(erb_lo + (b as f64) * erb_step).clamp(60.0, f_hi);
        out[i] = fc;
    }
    out
}

/// Initializes a strip's `L_0..L_4`, `M`, `D`, `S` parameters around target peak frequency `fc_hz`
/// and drive profile `seed_idx`, with exact **`w_ro_lr = 0`** (`0.000 dB` step-0 identity).
/// When `is_residual_tier` is `false` (`Lite`), candidates `0..3` favor clean single-stage `S_0`
/// ladders (`S_1..S_3` linear) so Stage 0 captures the primary nonlinearity cleanly; when `true`
/// (`Full..Ultra`), candidates `1..3` enable 2- and 3-stage `S_0 -> S_1 (-> S_2)` cascades to
/// refine higher-order nonlinear knees on top of the locked lower-tier signal.
pub(super) fn seed_strip_at_erb_peak(
    strip: &mut SonaV5StripF64,
    fc_hz: f64,
    seed_idx: usize,
    sample_rate_hz: f64,
    is_residual_tier: bool,
) {
    *strip = SonaV5StripF64::identity();
    seed_strip_staggered_m_and_d(strip);
    let max_fc = (0.42 * sample_rate_hz).max(2_000.0);
    let drive_profiles = [
        [0.75_f64, 1.55, 2.60, 4.20],
        [1.15, 2.10, 3.30, 5.20],
        [0.55, 1.25, 2.25, 3.65],
        [1.40, 2.45, 3.80, 6.00],
    ];
    let dp = drive_profiles[seed_idx % drive_profiles.len()];
    let g_even_sign = if seed_idx.is_multiple_of(2) {
        0.0
    } else {
        0.02
    };

    strip.w_in_mid = [1.0, 1.0, 1.0, 1.0];
    strip.w_in_side = [1.0, 1.0, 1.0, 1.0];
    if is_residual_tier && !seed_idx.is_multiple_of(2) {
        strip.w_hwy_mid = [0.25, 0.25, 0.25, 0.25];
        strip.w_hwy_side = [0.25, 0.25, 0.25, 0.25];
    }

    let pre_fc = match seed_idx % 4 {
        0 => (0.28 * fc_hz).clamp(60.0, 320.0),
        1 => (0.45 * fc_hz).clamp(80.0, 600.0),
        2 => fc_hz.clamp(120.0, max_fc),
        _ => (0.18 * fc_hz).clamp(50.0, 240.0),
    };
    let post_fc = match seed_idx % 4 {
        0 => (4.0 * fc_hz).clamp(2_000.0, 6_000.0),
        1 => (2.5 * fc_hz).clamp(1_400.0, 4_400.0),
        2 => (1.5 * fc_hz).clamp(900.0, 3_200.0),
        _ => (6.0 * fc_hz).clamp(2_800.0, 8_400.0),
    };
    let l4_fc = (2.2 * post_fc).clamp(2_400.0, max_fc);
    let l5_fc = (3.4 * post_fc).clamp(3_200.0, max_fc);

    for l in 0..4 {
        strip.stages_l[0].log2_fc_hz[l] = pre_fc.log2();
        strip.stages_l[0].k[l] = 2.0;
        match seed_idx % 4 {
            0 | 1 => {
                strip.stages_l[0].c_u[l] = 1.0;
                strip.stages_l[0].c_lp[l] = -1.0;
                strip.stages_l[0].c_bp[l] = -1.0;
            }
            2 => {
                strip.stages_l[0].c_u[l] = 0.85;
                strip.stages_l[0].c_lp[l] = -0.35;
                strip.stages_l[0].c_bp[l] = 0.25;
            }
            _ => {
                strip.stages_l[0].c_u[l] = 1.0;
                strip.stages_l[0].c_lp[l] = 0.0;
                strip.stages_l[0].c_bp[l] = 0.0;
            }
        }
        for stage in 1..4 {
            strip.stages_l[stage].log2_fc_hz[l] = post_fc.log2();
            strip.stages_l[stage].k[l] = 2.0;
            strip.stages_l[stage].c_u[l] = 1.0;
            strip.stages_l[stage].c_lp[l] = 0.0;
            strip.stages_l[stage].c_bp[l] = 0.0;
        }
        strip.stages_l[4].log2_fc_hz[l] = l4_fc.log2();
        strip.stages_l[4].k[l] = 2.0;
        strip.stages_l[4].c_u[l] = 1.0;
        strip.stages_l[4].c_lp[l] = 0.0;
        strip.stages_l[4].c_bp[l] = 0.0;
        strip.stages_l[5].log2_fc_hz[l] = l5_fc.log2();
        strip.stages_l[5].k[l] = 2.0;
    }

    for c in 0..4 {
        for l in 0..4 {
            if c == 0 {
                strip.stages_s[c].drive[l] = dp[l];
                strip.stages_s[c].g_even[l] = g_even_sign;
                strip.stages_s[c].wf_mix[l] = 0.0;
                strip.stages_s[c].lin_mix[l] = 0.0;
            } else if c == 1 {
                if !is_residual_tier {
                    if seed_idx % 4 == 3 {
                        strip.stages_s[c].drive[l] = 1.15;
                        strip.stages_s[c].lin_mix[l] = 0.0;
                    } else {
                        strip.stages_s[c].drive[l] = 1.0;
                        strip.stages_s[c].lin_mix[l] = 1.0;
                    }
                } else {
                    match seed_idx % 4 {
                        0 => {
                            strip.stages_s[c].drive[l] = 1.0;
                            strip.stages_s[c].lin_mix[l] = 1.0;
                        }
                        1 => {
                            strip.stages_s[c].drive[l] = 1.15;
                            strip.stages_s[c].lin_mix[l] = 0.0;
                        }
                        2 => {
                            strip.stages_s[c].drive[l] = 0.85;
                            strip.stages_s[c].lin_mix[l] = 0.0;
                        }
                        _ => {
                            strip.stages_s[c].drive[l] = 1.35;
                            strip.stages_s[c].lin_mix[l] = 0.0;
                        }
                    }
                }
                strip.stages_s[c].g_even[l] = 0.0;
                strip.stages_s[c].wf_mix[l] = 0.0;
            } else {
                if is_residual_tier && c == 2 && seed_idx % 4 == 3 {
                    strip.stages_s[c].drive[l] = 0.90;
                    strip.stages_s[c].lin_mix[l] = 0.0;
                } else {
                    strip.stages_s[c].drive[l] = 1.0;
                    strip.stages_s[c].lin_mix[l] = 1.0;
                }
                strip.stages_s[c].g_even[l] = 0.0;
                strip.stages_s[c].wf_mix[l] = 0.0;
            }
        }
    }
    strip.w_ro_lr = [[0.0; SONA_V5_FEATURES_PER_STRIP]; 2];
}

/// Initializes a broadband modulatable `Strip 0` (`c_u = 1.0, c_lp = 0.0, c_bp = 0.0` flat
/// pass-through at `ReferencePivot` with octave-spaced `L_0..L_5` SVF basis poles, descending
/// nonlinear `PolyADAA1` `S_0` drives `[2.60, 1.15, 0.45]` on Lanes `0..2`, and an exact linear
/// (`lin_mix = 1.0`) Lane `3` paired with the highest `L_5` pole).
///
/// Pairing the highest-frequency `L_5` tap (`Lane 3`) with an exact distortion-free linear lane
/// lets `VarPro` compensate `DECIM47_LIVE` `12..20 kHz` passband roll-off without injecting
/// high-drive intermodulation into upper ERB bands while keeping three graded saturation lanes
/// `[2.60, 1.15, 0.45]` for multi-regime nonlinear and `AFARS` modulation (`ADR-0030`, `REQ-1.6`,
/// `REQ-5.5`).
pub(super) fn seed_broadband_modulatable_strip(strip: &mut SonaV5StripF64, sample_rate_hz: f64) {
    *strip = SonaV5StripF64::identity();
    seed_strip_staggered_m_and_d(strip);
    strip.w_in_mid = [1.0, 1.0, 1.0, 1.0];
    strip.w_in_side = [1.0, 1.0, 1.0, 1.0];

    let max_fc = (0.38 * sample_rate_hz).max(2_000.0);
    let stage_fcs_hz: [[f64; 4]; 6] = [
        [90.0, 280.0, 900.0, 2_800.0],
        [160.0, 520.0, 1_700.0, 5_500.0],
        [250.0, 950.0, 3_400.0, 9_500.0],
        [350.0, 1_200.0, 4_200.0, 11_000.0],
        [450.0, 1_600.0, 5_600.0, 13_500.0],
        [600.0, 2_100.0, 7_200.0, 15_500.0],
    ];
    for (stage, fcs) in stage_fcs_hz.iter().enumerate() {
        for (l, &fc) in fcs.iter().enumerate() {
            strip.stages_l[stage].log2_fc_hz[l] = fc.clamp(40.0, max_fc).log2();
            strip.stages_l[stage].k[l] = core::f64::consts::SQRT_2;
            strip.stages_l[stage].c_u[l] = 1.0;
            strip.stages_l[stage].c_lp[l] = 0.0;
            strip.stages_l[stage].c_bp[l] = 0.0;
        }
    }

    let s0_drives = [2.60_f64, 1.15, 0.45, 1.0];
    let s0_lin_mix = [0.0_f64, 0.0, 0.0, 1.0];
    for l in 0..4 {
        strip.stages_s[0].drive[l] = s0_drives[l];
        strip.stages_s[0].g_even[l] = 0.0;
        strip.stages_s[0].wf_mix[l] = 0.0;
        strip.stages_s[0].lin_mix[l] = s0_lin_mix[l];
        for stage in &mut strip.stages_s[1..4] {
            stage.drive[l] = 1.0;
            stage.g_even[l] = 0.0;
            stage.wf_mix[l] = 0.0;
            stage.lin_mix[l] = 1.0;
        }
    }
    strip.w_ro_lr = [[0.0; SONA_V5_FEATURES_PER_STRIP]; 2];
}

/// Initializes a pure linear (`lin_mix = 1.0`) 6-stage cascaded TPT-SVF strip (`L_0..L_5`, zero
/// direct tap) from the dominant spectral passband `(f_lo, f_peak, f_hi)` of `spec` (`|H_BLA|`).
pub(super) fn seed_linear_svf_strip_from_spectrum(
    strip: &mut SonaV5StripF64,
    spec: &ErbSpectrum2048,
    seed_idx: usize,
    sample_rate_hz: f64,
) {
    *strip = SonaV5StripF64::identity();
    strip.w_in_mid = [1.0, 1.0, 1.0, 1.0];
    strip.w_in_side = [1.0, 1.0, 1.0, 1.0];

    let n = spec.freqs_hz.len().min(spec.h_l.len()).min(spec.h_r.len());
    let max_fc = (0.42 * sample_rate_hz).max(2_000.0);
    let mut peak_mag2 = 0.0_f64;
    let mut peak_idx = 0_usize;
    for i in 0..n {
        let m2 = spec.h_l[i][0] * spec.h_l[i][0]
            + spec.h_l[i][1] * spec.h_l[i][1]
            + spec.h_r[i][0] * spec.h_r[i][0]
            + spec.h_r[i][1] * spec.h_r[i][1];
        if m2 > peak_mag2 {
            peak_mag2 = m2;
            peak_idx = i;
        }
    }
    let f_peak = spec
        .freqs_hz
        .get(peak_idx)
        .copied()
        .unwrap_or(800.0)
        .clamp(40.0, max_fc);
    let thresh2 = 0.25 * peak_mag2; // -6 dB passband edge
    let mut f_lo = f_peak;
    let mut f_hi = f_peak;
    if thresh2 > 0.0 {
        for i in 0..n {
            let m2 = spec.h_l[i][0] * spec.h_l[i][0]
                + spec.h_l[i][1] * spec.h_l[i][1]
                + spec.h_r[i][0] * spec.h_r[i][0]
                + spec.h_r[i][1] * spec.h_r[i][1];
            if m2 >= thresh2 {
                let f = spec.freqs_hz[i].clamp(30.0, max_fc);
                f_lo = f_lo.min(f);
                f_hi = f_hi.max(f);
            }
        }
    }
    let k_profiles = [1.80_f64, 1.40, 2.20, 1.05];
    let k0 = k_profiles[seed_idx % k_profiles.len()];
    let f_geo = (f_lo * f_hi).sqrt().clamp(40.0, max_fc);

    // 4 complementary zero-direct-tap linear cascaded SVF lanes (12 poles total with L_4 & L_5):
    // Lane 0: 4-stage cascaded BP at f_geo; Lane 1: 4-stage cascaded LP at f_hi;
    // Lane 2: 2-stage HP (f_lo) + 2-stage LP (f_hi); Lane 3: 2-stage BP (f_peak) + 2-stage LP (f_hi).
    let lane_fcs = [f_geo, f_hi, f_lo, f_peak];
    for stage in 0..4 {
        for l in 0..4 {
            let fc = match (l, stage) {
                (2, 2 | 3) | (3, 2 | 3) => f_hi,
                _ => lane_fcs[l],
            };
            strip.stages_l[stage].log2_fc_hz[l] = fc.log2();
            strip.stages_l[stage].k[l] = k0;
            match (l, stage) {
                (0, _) | (3, 0 | 1) => {
                    strip.stages_l[stage].c_u[l] = 0.0;
                    strip.stages_l[stage].c_lp[l] = 0.0;
                    strip.stages_l[stage].c_bp[l] = 1.0;
                }
                (1, _) | (2, 2 | 3) | (3, 2 | 3) => {
                    strip.stages_l[stage].c_u[l] = 0.0;
                    strip.stages_l[stage].c_lp[l] = 1.0;
                    strip.stages_l[stage].c_bp[l] = 0.0;
                }
                (2, 0 | 1) => {
                    strip.stages_l[stage].c_u[l] = 1.0;
                    strip.stages_l[stage].c_lp[l] = -1.0;
                    strip.stages_l[stage].c_bp[l] = -k0;
                }
                _ => {}
            }
        }
        strip.stages_s[stage].drive = [1.0; 4];
        strip.stages_s[stage].lin_mix = [1.0; 4];
        strip.stages_s[stage].g_even = [0.0; 4];
        strip.stages_s[stage].wf_mix = [0.0; 4];
    }
    let l4_fcs = [f_geo, f_hi, f_peak, f_lo];
    let l5_fcs = [f_peak, f_hi, f_geo, f_lo];
    for l in 0..4 {
        strip.stages_l[4].log2_fc_hz[l] = l4_fcs[l].log2();
        strip.stages_l[4].k[l] = k0;
        strip.stages_l[4].c_u[l] = 1.0;
        strip.stages_l[4].c_lp[l] = 0.0;
        strip.stages_l[4].c_bp[l] = 0.0;
        strip.stages_l[5].log2_fc_hz[l] = l5_fcs[l].log2();
        strip.stages_l[5].k[l] = k0;
    }
    strip.w_ro_lr = [[0.0; SONA_V5_FEATURES_PER_STRIP]; 2];
}

/// Divides `spec`'s complex `H_BLA` bins (`h_l`, `h_r`) by the exact PDC-aligned `1x` transfer
/// function $H_{\text{core,unity}}(e^{j\omega})$ of a wire-snapped unity-passthrough `Strip 0`
/// (`HB31_LIVE` + `ADAA1` linear bypass + `DECIM47_LIVE` + `fp16` `W_ro` partition of unity),
/// smoothly tapering back to $1 + 0j$ across `[20.2, 21.4] kHz` (`[0.421, 0.446] f_s`) so
/// the `Strip 0` post-clip `[L_4 -> M_4 -> L_5]` warm start cancels `DECIM47` inverse-sinc
/// passband ripple across `0..20 kHz` without
/// amplifying the anti-aliasing transition band (`REQ-5.5`, `ADR-0030`).
pub(super) fn compensate_spec_for_unity_core_response(
    spec: &ErbSpectrum2048,
    sample_rate_hz: f64,
    oversample_factor: u16,
    header_flags: u16,
) -> Result<ErbSpectrum2048, TrainError> {
    const IMP_LEN: usize = 512;
    const IMP_OFFSET: usize = 64;

    let sr = sample_rate_hz.max(44_100.0);
    let m_core = if oversample_factor >= 2 && (sr as f32) <= OS_RATE_THRESH_192K_352K8_HZ {
        2
    } else {
        1
    };
    let pdc = if m_core == 2 {
        CORE_PDC_LIVE_2X
    } else {
        CORE_PDC_BYPASS_1X
    };

    let mut probe = SonaV5ModelF64::new(sr);
    probe.oversample_factor = oversample_factor;
    probe.header_flags = header_flags & (DNBN_FLAG_STEREO_OUT | DNBN_FLAG_SINGLE_INPUT);
    set_strip_unity_passthrough(&mut probe.strips[0]);
    probe.g_di_lr = [0.0, 0.0];
    snap_tier_to_exact_wire(&mut probe, Tier::Lite)?;

    let mut imp = [0.0_f64; IMP_LEN];
    imp[IMP_OFFSET] = 1.0;
    let fwd = eval_v5_model_forward(
        &probe,
        &imp,
        &imp,
        &SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor,
            ..SonaV5EvalConfig::default()
        },
    )?;

    let center = (IMP_OFFSET + pdc) as f64;
    let f_full = 20_200.0_f64.min(0.421 * sr);
    let f_zero = 21_400.0_f64.min(0.446 * sr).max(f_full + 1.0);
    let n_bins = spec.freqs_hz.len().min(spec.h_l.len()).min(spec.h_r.len());
    let mut out = spec.clone();

    for i in 0..n_bins {
        let f = spec.freqs_hz[i];
        let alpha = if f <= f_full {
            1.0
        } else if f >= f_zero {
            0.0
        } else {
            let t = (f - f_full) / (f_zero - f_full);
            0.5 * (1.0 + (PI * t).cos())
        };
        if alpha <= 0.0 {
            continue;
        }
        let w = TAU * f / sr;
        let phi0 = w * center;
        let (mut c, mut s) = (phi0.cos(), phi0.sin());
        let (dc, ds) = (w.cos(), (-w).sin());
        let mut hc_re = 0.0_f64;
        let mut hc_im = 0.0_f64;
        for &y in &fwd.out_l {
            hc_re += y * c;
            hc_im += y * s;
            let next_c = c * dc - s * ds;
            let next_s = c * ds + s * dc;
            c = next_c;
            s = next_s;
        }
        let eff_re = (1.0 - alpha) + alpha * hc_re;
        let eff_im = alpha * hc_im;
        let mag_sq = eff_re * eff_re + eff_im * eff_im;
        if mag_sq >= 0.49 {
            let hl = out.h_l[i];
            let hr = out.h_r[i];
            out.h_l[i] = [
                (hl[0] * eff_re + hl[1] * eff_im) / mag_sq,
                (hl[1] * eff_re - hl[0] * eff_im) / mag_sq,
            ];
            out.h_r[i] = [
                (hr[0] * eff_re + hr[1] * eff_im) / mag_sq,
                (hr[1] * eff_re - hr[0] * eff_im) / mag_sq,
            ];
        }
    }
    Ok(out)
}

/// Inputs forwarded to [`seed_pass1_acoustic_spectrum_and_model`].
pub(super) struct Pass1AcousticSeedInput<'a> {
    pub precomputed_bla_spec: Option<&'a ErbSpectrum2048>,
    pub anchor_bla_spectra: &'a [ErbSpectrum2048],
    pub allow_unexcited_wh_split: bool,
    pub full: StereoTrainingPairs<'a>,
    pub aligned: StereoTrainingPairs<'a>,
    pub vf_lite_cfg: &'a crate::solver::vector_fit::ErbVectorFitConfig,
}

/// Runs Pass-1 `< 5 ms` ERB Vector Fitting (either from a precomputed `ErbSpectrum2048` or from
/// PDC-aligned `aligned` audio), factorizing pre-clip `H_BLA / H_post` vs. post-clip `H_post`
/// spectra via [`factorize_wiener_hammerstein_spectra`] and compensating `H_post` for
/// unity-passthrough `Strip 0` (`HB31_LIVE`/`DECIM47_LIVE` + `ADAA1` linear bypass + `fp16`
/// `W_ro`) response before projecting `[L_4 -> M_4 -> L_5]` + `[16, 32, 48, 64]` `1x` `T`
/// reflections (`ADR-0030`, `REQ-1.6`).
pub(super) fn seed_pass1_acoustic_spectrum_and_model(
    model: &mut SonaV5ModelF64,
    inp: &Pass1AcousticSeedInput<'_>,
) -> Result<
    (
        ErbSpectrum2048,
        ErbVectorFitResult,
        WienerHammersteinSplitResult,
    ),
    TrainError,
> {
    let sr = model.sample_rate_hz;
    let os = model.oversample_factor;
    let flags = model.header_flags;
    let has_controls = !model.controls.is_empty();
    if let Some(pre_spec) = inp.precomputed_bla_spec {
        let wh = factorize_wiener_hammerstein_spectra(&WienerHammersteinSplitInput {
            star_bla_spec: pre_spec,
            aligned_audio: inp.allow_unexcited_wh_split.then_some(inp.aligned),
            bla_framing: inp.vf_lite_cfg.bla_framing.as_ref(),
            anchor_bla_spectra: inp.anchor_bla_spectra,
        })?;
        let target_post = if wh.split_active {
            &wh.post_spec
        } else {
            pre_spec
        };
        let comp_spec = compensate_spec_for_unity_core_response(target_post, sr, os, flags)?;
        let mut fit =
            crate::solver::vector_fit::fit_acoustic_erb_vector_fit(&comp_spec, inp.vf_lite_cfg)?;
        if fit.modal_valid {
            apply_post_modal_fit_for_model(model, &mut fit, target_post, has_controls);
            Ok((comp_spec, fit, wh))
        } else {
            Ok((target_post.clone(), fit, wh))
        }
    } else {
        let raw_spec = crate::solver::vector_fit::estimate_erb_bla_spectrum_with_framing(
            inp.aligned.in_l,
            inp.aligned.in_r,
            inp.aligned.target_l,
            inp.aligned.target_r,
            sr,
            crate::solver::vector_fit::NUM_ERB_VF_BINS,
            inp.vf_lite_cfg.bla_framing.as_ref(),
        )?;
        let wh = factorize_wiener_hammerstein_spectra(&WienerHammersteinSplitInput {
            star_bla_spec: &raw_spec,
            aligned_audio: inp.allow_unexcited_wh_split.then_some(inp.aligned),
            bla_framing: inp.vf_lite_cfg.bla_framing.as_ref(),
            anchor_bla_spectra: inp.anchor_bla_spectra,
        })?;
        if wh.split_active {
            let comp_spec = compensate_spec_for_unity_core_response(&wh.post_spec, sr, os, flags)?;
            let mut fit_comp = crate::solver::vector_fit::fit_acoustic_erb_vector_fit_with_audio(
                &comp_spec,
                Some(inp.aligned.in_l),
                Some(inp.aligned.target_l),
                inp.vf_lite_cfg,
            )?;
            if fit_comp.modal_valid {
                apply_post_modal_fit_for_model(model, &mut fit_comp, &wh.post_spec, has_controls);
                return Ok((comp_spec, fit_comp, wh));
            }
            return Ok((wh.post_spec.clone(), fit_comp, wh));
        }

        let mut fit = crate::solver::vector_fit::seed_v5_acoustic_and_temporal_from_audio(
            model,
            inp.full.in_l,
            inp.full.in_r,
            inp.full.target_l,
            inp.full.target_r,
            inp.vf_lite_cfg,
        )?;
        if fit.modal_valid {
            let comp_spec = compensate_spec_for_unity_core_response(&raw_spec, sr, os, flags)?;
            let mut fit_comp = crate::solver::vector_fit::fit_acoustic_erb_vector_fit_with_audio(
                &comp_spec,
                Some(inp.aligned.in_l),
                Some(inp.aligned.target_l),
                inp.vf_lite_cfg,
            )?;
            if fit_comp.modal_valid {
                fit_comp.op_t_delay_seeds_48k = fit.op_t_delay_seeds_48k;
                fit_comp.ssm_lfo_seed = fit.ssm_lfo_seed;
                apply_post_modal_fit_for_model(model, &mut fit_comp, &raw_spec, has_controls);
                fit = fit_comp;
                return Ok((comp_spec, fit, wh));
            }
            apply_post_modal_fit_for_model(model, &mut fit, &raw_spec, has_controls);
        }
        Ok((raw_spec, fit, wh))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::vector_fit::{ErbVectorFitConfig, fit_acoustic_erb_vector_fit};

    #[test]
    fn test_unity_core_compensation_cancels_decim47_passband_ripple() {
        let sr = 48_000.0;
        let freqs: Vec<f64> = (0..256)
            .map(|k| 25.0 * (21_200.0 / 25.0_f64).powf((k as f64) / 255.0))
            .collect();
        let raw_spec = ErbSpectrum2048 {
            sample_rate_hz: sr,
            freqs_hz: freqs.clone(),
            h_l: vec![[1.0, 0.0]; freqs.len()],
            h_r: vec![[1.0, 0.0]; freqs.len()],
            weights: vec![1.0; freqs.len()],
            ir_l: Vec::new(),
            ir_r: Vec::new(),
        };
        let comp = compensate_spec_for_unity_core_response(
            &raw_spec,
            sr,
            2,
            DNBN_FLAG_STEREO_OUT | DNBN_FLAG_SINGLE_INPUT,
        )
        .unwrap();
        let fit = fit_acoustic_erb_vector_fit(
            &comp,
            &ErbVectorFitConfig {
                num_modal_biquads: 8,
                max_t_reflections: 0,
                core_oversample_factor: 2,
                ..ErbVectorFitConfig::default()
            },
        )
        .unwrap();
        assert!(fit.modal_valid);
        let mut model = SonaV5ModelF64::new(sr);
        model.oversample_factor = 2;
        model.header_flags = DNBN_FLAG_STEREO_OUT | DNBN_FLAG_SINGLE_INPUT;
        apply_post_modal_fit_to_model(&mut model, &fit);
        snap_tier_to_exact_wire(&mut model, Tier::Lite).unwrap();

        let mut imp = [0.0_f64; 512];
        imp[64] = 1.0;
        let fwd = eval_v5_model_forward(
            &model,
            &imp,
            &imp,
            &SonaV5EvalConfig {
                tier: Tier::Lite,
                sample_rate_hz: sr,
                oversample_factor: 2,
                ..SonaV5EvalConfig::default()
            },
        )
        .unwrap();
        // Verify full engine magnitude error at 15,505 Hz drops well below Ultra's 0.10 dB ceiling.
        let w = TAU * 15_504.63 / sr;
        let center = (64 + CORE_PDC_LIVE_2X) as f64;
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        for (n, &y) in fwd.out_l.iter().enumerate() {
            let ang = -w * ((n as f64) - center);
            re += y * ang.cos();
            im += y * ang.sin();
        }
        let err_db = 20.0 * (re * re + im * im).sqrt().log10().abs();
        assert!(
            err_db < 0.05,
            "Expected compensated unity-core + [L_4 -> M_4 -> L_5] ripple < 0.05 dB at 15.5 kHz, got {err_db:.4} dB"
        );
    }

    #[test]
    fn test_seed_broadband_modulatable_strip_preserves_nonlinear_atom_s_and_svf_basis() {
        let mut strip = SonaV5StripF64::identity();
        seed_broadband_modulatable_strip(&mut strip, 48_000.0);
        assert_eq!(strip.w_in_mid, [1.0; 4]);
        assert_eq!(strip.w_in_side, [1.0; 4]);
        assert_eq!(strip.stages_s[0].lin_mix, [0.0, 0.0, 0.0, 1.0]);
        assert!(
            strip.stages_s[0].drive[..3]
                .windows(2)
                .all(|w| w[0] > w[1] && w[1] > 0.0)
        );
        for st in &strip.stages_l {
            assert_eq!(st.c_u, [1.0; 4]);
            assert_eq!(st.c_lp, [0.0; 4]);
            assert_eq!(st.c_bp, [0.0; 4]);
            assert!(st.log2_fc_hz.windows(2).all(|w| w[0] < w[1]));
        }

        // Verify linear Lane 3 + OCTAVE_BUTTERWORTH L_4/L_5 clears Ultra spin_2d_db <= 0.15
        // under dual-mode VarPro with lock_g_di_zero=true on a mild cubic broadband target.
        let sr = 48_000.0;
        let n = 8_192;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                let amp = [0.75, 0.15, 0.55, 0.35][(i * 4) / n];
                let s: f64 = (0..16)
                    .map(|k| {
                        let f = 70.0 * (16_000.0 / 70.0_f64).powf((k as f64) / 15.0);
                        (TAU * f * t + (k as f64) * 1.13).sin()
                    })
                    .sum();
                amp * (s / 8.0)
            })
            .collect();
        let pdc = CORE_PDC_LIVE_2X;
        let mut tgt = vec![0.0_f64; n];
        for i in pdc..n {
            let d = 0.65 * dry[i - pdc];
            tgt[i] = 0.85 * (0.88 * d + 0.12 * d.tanh());
        }
        let mut model = SonaV5ModelF64::new(sr);
        model.oversample_factor = 2;
        model.header_flags = DNBN_FLAG_SINGLE_INPUT;
        seed_broadband_modulatable_strip(&mut model.strips[0], sr);
        crate::solver::vector_fit::kautz_map::seed_octave_butterworth_strip_l45(
            &mut model.strips[0],
            [0.55, 0.55],
        );
        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 2,
            ..SonaV5EvalConfig::default()
        };
        let vp_cfg = crate::solver::varpro::VarProConfig {
            warmup_frames: 64 + pdc,
            lock_g_di_zero: true,
            ..crate::solver::varpro::VarProConfig::default()
        };
        let solved = dual_mode::solve_dual_mode_varpro_readout_bundle(
            &model,
            &model,
            StereoTrainingPairs {
                in_l: &dry,
                in_r: &dry,
                target_l: &tgt,
                target_r: &tgt,
            },
            &eval_cfg,
            &vp_cfg,
            None,
        )
        .unwrap()
        .dual_unreg
        .expect("dual-mode solved model");
        let fwd_l = eval_v5_model_forward(&solved, &dry, &dry, &eval_cfg).unwrap();
        let guide = crate::perceptual::loss::build_dry_guide_signal(&dry, &dry, true);
        let ev_l = crate::perceptual::uatt::UattEvaluator::new(
            &guide[pdc + 64..],
            &tgt[pdc + 64..],
            &tgt[pdc + 64..],
            sr,
            0.0,
            false,
        )
        .unwrap();
        let sum_l = ev_l
            .evaluate(
                Tier::Ultra,
                &fwd_l.out_l[pdc + 64..],
                &fwd_l.out_r[pdc + 64..],
                false,
            )
            .unwrap();
        let ev_m4 =
            dual_mode::build_aligned_master4x_uatt_evaluator(&guide, &tgt, &tgt, sr, 2, false)
                .unwrap()
                .unwrap();
        let (sum_m4, _) = dual_mode::eval_master4x_aligned_uatt_and_rms(
            &solved,
            Tier::Lite,
            (&dry, &dry),
            sr,
            2,
            Some(&ev_m4),
            false,
        )
        .unwrap();
        assert!(
            sum_l.domains.spin_2d_db <= 0.15
                && sum_m4.domains.spin_2d_db <= 0.15
                && sum_l.domains.am_slow_db <= 0.30
                && sum_m4.domains.am_slow_db <= 0.30,
            "Lane-3 linear broadband seed must clear Ultra spin/amS: L(pl={:.2},amS={:.3},spin={:.3}) M4(pl={:.2},amS={:.3},spin={:.3})",
            sum_l.domains.phase_lock_db,
            sum_l.domains.am_slow_db,
            sum_l.domains.spin_2d_db,
            sum_m4.domains.phase_lock_db,
            sum_m4.domains.am_slow_db,
            sum_m4.domains.spin_2d_db
        );

        // Cover `find_top_erb_residual_peaks` short fallback and `seed_linear_svf_strip_from_spectrum`.
        let fallback_peaks = find_top_erb_residual_peaks(&[0.1; 16], &[0.1; 16], 48_000.0, 0);
        assert_eq!(fallback_peaks, [220.0, 720.0, 2_100.0, 5_400.0]);
        let freqs: Vec<f64> = (0..64)
            .map(|k| 40.0 * (16_000.0 / 40.0_f64).powf((k as f64) / 63.0))
            .collect();
        let h_bp: Vec<[f64; 2]> = freqs
            .iter()
            .map(|&f| {
                let g = (-((f / 900.0).ln().powi(2)) * 2.0).exp();
                [g, 0.0]
            })
            .collect();
        let bp_spec = ErbSpectrum2048 {
            sample_rate_hz: 48_000.0,
            freqs_hz: freqs,
            h_l: h_bp.clone(),
            h_r: h_bp,
            weights: vec![1.0; 64],
            ir_l: Vec::new(),
            ir_r: Vec::new(),
        };
        for seed_idx in 0..4 {
            seed_linear_svf_strip_from_spectrum(&mut strip, &bp_spec, seed_idx, 48_000.0);
            assert_eq!(strip.stages_s[0].lin_mix, [1.0; 4]);
            assert_eq!(strip.w_ro_lr[0][0], 0.0);
        }
    }
}
