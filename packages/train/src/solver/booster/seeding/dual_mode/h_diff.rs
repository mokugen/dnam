//! Analytical `~15 us`, `64`-bin per-tap-family `Live 2x - Master 4x` dual-rate discrepancy
//! Gram `H_diff` (`ADR-0030`, `REQ-5.5 < 0.06 dB`, `ref[train.pipeline.nested-varpro-schur]`).
//!
//! Evaluates exact small-signal complex transfer functions for every strip readout column across
//! `64` ERB-spaced passband frequencies (`40 Hz..19.5 kHz`) at `f_{s,core} = 2 * f_s` (`Live 2x`,
//! including `HB31_LIVE` + `DECIM47_LIVE` passband ripple, `ADAA1` half-sample linear delay, and
//! `L_2` vs `L_4/L_5` `TPT-SVF` `tan(pi f / f_{s,core})` warping) vs `f_{s,core} = 4 * f_s`
//! (`Master 4x`, including `Box2` + binomial `4x` delay and reduced bilinear warping), setting
//! `Delta H_{G_di} === 0` identically (`G_di` is exact integer-PDC dual-rate invariant).

use core::f64::consts::{PI, TAU};

use dnam_kernels::{
    DECIM47_CENTER_TAPS, DECIM47_EVEN_PAIR_COUNT, DECIM47_EVEN_PAIRS_OUTER, DECIM47_ODD_PAIR_COUNT,
    DECIM47_ODD_PAIRS_OUTER, DECIM63_CENTER_TAPS, DECIM63_EVEN_PAIR_COUNT,
    DECIM63_EVEN_PAIRS_OUTER, DECIM63_ODD_PAIR_COUNT, DECIM63_ODD_PAIRS_OUTER, HB23_ODD_TAP_COUNT,
    HB23_ODD_TAPS_OUTER, HB31_ODD_TAP_COUNT, HB31_ODD_TAPS_OUTER, HB63_ODD_TAP_COUNT,
    HB63_ODD_TAPS_OUTER, LOG_VCA_MAX_C_KNEE, LOG_VCA_MAX_OCT, LOG_VCA_MIN_C_KNEE, LOG_VCA_MIN_OCT,
    SONA_V5_FEATURES_PER_STRIP, decim47_live_table_index, decim63_master_table_index,
    os_rate_bracket_from_sr_hz,
};
use dnam_vm::Tier;
use dnam_vm::bin::DNBN_FLAG_STEREO_OUT;

use crate::error::TrainError;
use crate::linalg::cholesky::{
    factorize_uplo_u_cholesky_exact_no_ridge, solve_factorized_uplo_u, solve_uplo_u_cholesky,
};
use crate::solver::eval::SonaV5EvalConfig;
use crate::solver::model::{SonaV5ModelF64, SonaV5StripF64, StereoTrainingPairs};
use crate::solver::varpro::{
    DryGuideZoneWeights, Erb36WhiteningFilter, SONA_V5_AUX_COL, SONA_V5_G_DI_COL, VarProConfig,
    apply_zone_and_erb_weighting_unlocked, extract_v5_basis_matrix_1x,
    filter_basis_by_t_reflections, pack_model_readout_weights, strip_basis_col_offset,
    tier_basis_dim, unpack_readout_weights_into_model,
};
use crate::solver::vector_fit::hz_to_erb;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::super::super::wire_snap::{enforce_lower_tier_lock, snap_tier_to_exact_wire};

/// Canonical number of ERB-spaced passband frequencies (`64`) evaluated in `H_diff`.
pub const H_DIFF_NUM_BINS: usize = 64;

/// Default relative penalty weight `lambda_diff_rel` scaling `H_diff` against the `Live 2x` Gram.
pub const H_DIFF_DEFAULT_REL_WEIGHT: f64 = 0.35;

const H_DIFF_F_LO_HZ: f64 = 40.0;
const H_DIFF_F_HI_HZ: f64 = 19_500.0;

const _: () = assert!(
    H_DIFF_NUM_BINS == 64 && H_DIFF_DEFAULT_REL_WEIGHT > 0.0 && H_DIFF_F_LO_HZ < H_DIFF_F_HI_HZ
);

#[inline]
fn cmul(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

#[inline]
fn cadd(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

#[inline]
fn cdiv(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    let d = (b[0] * b[0] + b[1] * b[1]).max(1.0e-24);
    [
        (a[0] * b[0] + a[1] * b[1]) / d,
        (a[1] * b[0] - a[0] * b[1]) / d,
    ]
}

/// Evaluates zero-phase-centered `HB31_LIVE` `1x -> 2x` upsampler magnitude response at host
/// frequency `f_hz` (`2x` core rate `2 * sr`).
#[inline]
fn eval_hb31_live_zero_phase(f_hz: f64, sr: f64) -> f64 {
    let w2 = TAU * f_hz / (2.0 * sr);
    let mut sum = 1.0_f64; // center tap = 1.0 (gain 2x normalized to unity DC)
    for k in 0..HB31_ODD_TAP_COUNT {
        let m = (2 * (HB31_ODD_TAP_COUNT - k) - 1) as f64;
        sum += 2.0 * f64::from(HB31_ODD_TAPS_OUTER[k]) * (m * w2).cos();
    }
    0.5 * sum
}

/// Evaluates zero-phase-centered `HB63_MASTER` `1x -> 2x` upsampler magnitude response.
#[inline]
fn eval_hb63_master_zero_phase(f_hz: f64, sr: f64) -> f64 {
    let w2 = TAU * f_hz / (2.0 * sr);
    let mut sum = 1.0_f64;
    for k in 0..HB63_ODD_TAP_COUNT {
        let m = (2 * (HB63_ODD_TAP_COUNT - k) - 1) as f64;
        sum += 2.0 * f64::from(HB63_ODD_TAPS_OUTER[k]) * (m * w2).cos();
    }
    0.5 * sum
}

/// Evaluates zero-phase-centered `HB23` `2x <-> 4x` half-band magnitude response.
#[inline]
fn eval_hb23_zero_phase(f_hz: f64, sr: f64) -> f64 {
    let w4 = TAU * f_hz / (4.0 * sr);
    let mut sum = 1.0_f64;
    for k in 0..HB23_ODD_TAP_COUNT {
        let m = (2 * (HB23_ODD_TAP_COUNT - k) - 1) as f64;
        sum += 2.0 * f64::from(HB23_ODD_TAPS_OUTER[k]) * (m * w4).cos();
    }
    0.5 * sum
}

/// Evaluates zero-phase-centered `DECIM63_MASTER` `2x -> 1x` downsampler response.
#[inline]
fn eval_decim63_master_zero_phase(f_hz: f64, sr: f64, table_idx: usize) -> f64 {
    let w2 = TAU * f_hz / (2.0 * sr);
    let mut sum = f64::from(DECIM63_CENTER_TAPS[table_idx]);
    let odd = &DECIM63_ODD_PAIRS_OUTER[table_idx];
    let even = &DECIM63_EVEN_PAIRS_OUTER[table_idx];
    for k in 0..DECIM63_ODD_PAIR_COUNT {
        let m = (2 * (DECIM63_ODD_PAIR_COUNT - k) - 1) as f64;
        sum += 2.0 * f64::from(odd[k]) * (m * w2).cos();
    }
    for j in 0..DECIM63_EVEN_PAIR_COUNT {
        let m = (2 * (DECIM63_EVEN_PAIR_COUNT - j)) as f64;
        sum += 2.0 * f64::from(even[j]) * (m * w2).cos();
    }
    sum
}

/// Evaluates zero-phase-centered `DECIM47_LIVE` `2x -> 1x` downsampler response at host
/// frequency `f_hz` using the rate-bracketed `DECIM47` table.
#[inline]
fn eval_decim47_live_zero_phase(f_hz: f64, sr: f64, table_idx: usize) -> f64 {
    let w2 = TAU * f_hz / (2.0 * sr);
    let mut sum = f64::from(DECIM47_CENTER_TAPS[table_idx]);
    let odd = &DECIM47_ODD_PAIRS_OUTER[table_idx];
    let even = &DECIM47_EVEN_PAIRS_OUTER[table_idx];
    for k in 0..DECIM47_ODD_PAIR_COUNT {
        let m = (2 * (DECIM47_ODD_PAIR_COUNT - k) - 1) as f64;
        sum += 2.0 * f64::from(odd[k]) * (m * w2).cos();
    }
    for j in 0..DECIM47_EVEN_PAIR_COUNT {
        let m = (2 * (DECIM47_EVEN_PAIR_COUNT - j)) as f64;
        sum += 2.0 * f64::from(even[j]) * (m * w2).cos();
    }
    sum
}

/// Evaluates exact zero-phase-centered `TPT-SVF` (`LP`, `BP`, `HP`) transfer responses at core
/// rate `f_s_core` using bilinear `s_d = j * tan(pi * f / f_s_core)` and `g = tan(pi * fc / f_s_core)`.
#[inline]
fn eval_tpt_svf_taps(
    log2_fc_hz: f64,
    k_raw: f64,
    tan_half_w: f64,
    f_s_core: f64,
) -> ([f64; 2], [f64; 2], [f64; 2]) {
    let fc = (2.0_f64.powf(log2_fc_hz)).clamp(16.0, 0.48 * f_s_core);
    let g = (PI * fc / f_s_core).tan().clamp(1.0e-5, 25.0);
    let k = k_raw.clamp(0.01, 4.0);
    // D(j*t) = (g^2 - t^2) + j * (k * g * t)
    let den = [g * g - tan_half_w * tan_half_w, k * g * tan_half_w];
    let lp = cdiv([g * g, 0.0], den);
    let bp = cdiv([0.0, g * tan_half_w], den);
    let hp = cdiv([-tan_half_w * tan_half_w, 0.0], den);
    (lp, bp, hp)
}

/// Evaluates all `28` small-signal complex strip readout tap transfer functions at host frequency
/// `f_hz` for core oversampling factor `m_core in {2, 4}` (`Live 2x` vs `Master 4x`).
fn eval_strip_28_taps_at_freq(
    strip: &SonaV5StripF64,
    f_hz: f64,
    sr: f64,
    m_core: usize,
    ch: usize,
    is_stereo: bool,
    os_scalar: f64,
) -> [[f64; 2]; SONA_V5_FEATURES_PER_STRIP] {
    let f_s_core = sr * (m_core as f64);
    let half_w = PI * f_hz / f_s_core;
    let tan_half_w = half_w.tan();
    let cos_half_w = half_w.cos();
    let is_m4 = m_core >= 4;

    // Input ingress vector (`u_in = [1, 0]` on channel `ch`).
    let sgn = if ch == 0 { 1.0 } else { -1.0 };
    let mut x = [[0.0_f64; 2]; 4];
    for l in 0..4 {
        let g_in = if is_stereo {
            0.5 * (strip.w_in_mid[l] + sgn * strip.w_in_side[l])
        } else {
            strip.w_in_mid[l]
        };
        x[l] = [g_in * os_scalar, 0.0];
    }

    let mut taps = [[0.0_f64; 2]; SONA_V5_FEATURES_PER_STRIP];

    // Cells 0..4: [L_c -> M_c -> D_c -> S_c].
    for c in 0..4 {
        let mut y_l = [[0.0_f64; 2]; 4];
        let st_l = &strip.stages_l[c];
        for l in 0..4 {
            let (lp, bp, _) =
                eval_tpt_svf_taps(st_l.log2_fc_hz[l], st_l.k[l], tan_half_w, f_s_core);
            let h_lp = cmul(x[l], lp);
            let h_bp = cmul(x[l], bp);
            if c == 2 {
                // `L_2` taps bypass `S_2..S_3` and carry binomial `[1,2,1]/4` (2x) or `[1,4,6,4,1]/16` (4x).
                let l2_align = if is_m4 {
                    cos_half_w.powi(4)
                } else {
                    cos_half_w * cos_half_w
                };
                taps[l] = [h_lp[0] * l2_align, h_lp[1] * l2_align];
                taps[4 + l] = [h_bp[0] * l2_align, h_bp[1] * l2_align];
            }
            let cu = st_l.c_u[l];
            let clp = st_l.c_lp[l];
            let cbp = st_l.c_bp[l];
            y_l[l] = [
                cu * x[l][0] + clp * h_lp[0] + cbp * h_bp[0],
                cu * x[l][1] + clp * h_lp[1] + cbp * h_bp[1],
            ];
        }

        // Mix M_c (`4x4` contractive matrix).
        let cols = &strip.stages_m[c].cols;
        let mut y_m = [[0.0_f64; 2]; 4];
        for row in 0..4 {
            let mut acc = [0.0_f64; 2];
            for col in 0..4 {
                let w = cols[col][row];
                acc[0] += w * y_l[col][0];
                acc[1] += w * y_l[col][1];
            }
            y_m[row] = acc;
        }

        // Small-signal `D_c` static VCA gain (`e = 0`) + `S_c` exact small-signal slope & ADAA1/Box2.
        let st_d = &strip.stages_d[c];
        let st_s = &strip.stages_s[c];
        for l in 0..4 {
            let ck = st_d.vca_c_knee[l]
                .clamp(f64::from(LOG_VCA_MIN_C_KNEE), f64::from(LOG_VCA_MAX_C_KNEE));
            let ls = st_d.vca_l_scale[l].clamp(-40.0, 40.0);
            let sl = st_d.vca_slope[l].clamp(-32.0, 32.0);
            let bm =
                st_d.vca_b_makeup[l].clamp(f64::from(LOG_VCA_MIN_OCT), f64::from(LOG_VCA_MAX_OCT));
            let excess_oct = (ck.log2() - ls).max(0.0);
            let g_vca = 2.0_f64.powf(
                (bm - sl * excess_oct)
                    .clamp(f64::from(LOG_VCA_MIN_OCT), f64::from(LOG_VCA_MAX_OCT)),
            );
            let lin_m = st_s.lin_mix[l].clamp(0.0, 1.0);
            let drv = st_s.drive[l].clamp(0.0, 16.0);
            let wf_m = st_s.wf_mix[l].clamp(0.0, 1.0);
            // Exact small-signal `ShapeS` slopes at `u -> 0`: `AlgADAA1(0.5)'(0) = 1.5`,
            // `C2_wf_odd'(0) = 1.0` (`cell_math::eval_alg_adaa1_f64_val_and_derivs`).
            let nl_slope = (1.0 - lin_m) * drv * (1.5 * (1.0 - wf_m) + wf_m);
            // Linear branch delay factor: `cos(w_core/2)` at 2x, `cos^2(w_core/2)` at 4x.
            // Nonlinear branch: `ADAA1` linear approx `cos(w_core/2)` at 2x, `ADAA1 * Box2 = cos^2` at 4x.
            let cell_amp = if is_m4 {
                cos_half_w * cos_half_w
            } else {
                cos_half_w
            };
            let g_cell = g_vca * (lin_m + nl_slope) * cell_amp;
            x[l] = [y_m[l][0] * g_cell, y_m[l][1] * g_cell];
        }
    }

    // Post-S_3 `[L_4 -> M_4 -> L_5]` taps (`8..28`), scaled by `post_s3_b_modal`.
    let mut y_l4 = [[0.0_f64; 2]; 4];
    let l4 = &strip.stages_l[4];
    for l in 0..4 {
        let (lp, bp, _) = eval_tpt_svf_taps(l4.log2_fc_hz[l], l4.k[l], tan_half_w, f_s_core);
        let h_lp = cmul(x[l], lp);
        let h_bp = cmul(x[l], bp);
        let bm4 = strip.post_s3_b_modal[l];
        taps[8 + l] = [h_lp[0] * bm4, h_lp[1] * bm4];
        taps[12 + l] = [h_bp[0] * bm4, h_bp[1] * bm4];
        y_l4[l] = [
            l4.c_u[l] * x[l][0] + l4.c_lp[l] * h_lp[0] + l4.c_bp[l] * h_bp[0],
            l4.c_u[l] * x[l][1] + l4.c_lp[l] * h_lp[1] + l4.c_bp[l] * h_bp[1],
        ];
    }

    let cols4 = &strip.stages_m[4].cols;
    let mut u_l5 = [[0.0_f64; 2]; 4];
    for row in 0..4 {
        let mut acc = [0.0_f64; 2];
        for col in 0..4 {
            let w = cols4[col][row];
            acc[0] += w * y_l4[col][0];
            acc[1] += w * y_l4[col][1];
        }
        u_l5[row] = acc;
    }

    let l5 = &strip.stages_l[5];
    for l in 0..4 {
        let (lp, bp, hp) = eval_tpt_svf_taps(l5.log2_fc_hz[l], l5.k[l], tan_half_w, f_s_core);
        let bm5 = strip.post_s3_b_modal[4 + l];
        let h_lp = cmul(u_l5[l], lp);
        let h_bp = cmul(u_l5[l], bp);
        let h_hp = cmul(u_l5[l], hp);
        taps[16 + l] = [h_lp[0] * bm5, h_lp[1] * bm5];
        taps[20 + l] = [h_bp[0] * bm5, h_bp[1] * bm5];
        taps[24 + l] = [h_hp[0] * bm5, h_hp[1] * bm5];
    }

    taps
}

/// Evaluates `1 + g_refl * H_{T_refl, ch}(f_hz)` across active reflection taps for `tier`.
fn eval_t_refl_factor_at_freq(
    model: &SonaV5ModelF64,
    tier: Tier,
    f_hz: f64,
    sr: f64,
    ch: usize,
) -> [f64; 2] {
    let n_refl = SonaV5ModelF64::tier_t_refl_count(tier);
    let w = TAU * f_hz / sr;
    let sr_scale = sr / 48_000.0;
    let mut acc = [1.0_f64, 0.0];
    for r in 0..n_refl {
        let tap = &model.t_reflections[r];
        if tap.delay_samples_48k <= 0.0 {
            continue;
        }
        let g = if ch == 0 { tap.gain_l } else { tap.gain_r };
        if g.abs() <= 1.0e-12 {
            continue;
        }
        let d_samp = tap.delay_samples_48k * sr_scale;
        let (s, c) = (-w * d_samp).sin_cos();
        let mut h_tap = [g * c, g * s];
        if tap.damp_log2_fc_hz > 0.0 {
            let fc = 2.0_f64.powf(tap.damp_log2_fc_hz).clamp(20.0, 0.49 * sr);
            let alpha = 1.0 - (-TAU * fc / sr).exp();
            let a1 = 1.0 - alpha;
            let (sw, cw) = w.sin_cos();
            let lp = cdiv([alpha, 0.0], [1.0 - a1 * cw, a1 * sw]);
            h_tap = cmul(h_tap, lp);
        }
        acc = cadd(acc, h_tap);
    }
    acc
}

/// Builds the `~15 us` `64`-bin per-tap-family analytical `Live 2x - Master 4x` transfer
/// discrepancy Gram `(H_diff_L, H_diff_R)` (`uplo='U'`, dimension `tier_basis_dim(tier)`).
///
/// Captures `L_2` (`cols 0..8`) vs `L_4/L_5` (`cols 8..28`) `TPT-SVF` bilinear warping, `ADAA1` /
/// `Box2` delay droop, and `HB31_LIVE` + `DECIM47_LIVE` passband ripple, while leaving `G_di`
/// (`col = 28`) and `AUX` (`col = 29`) strictly `0.0` (`REQ-5.5`).
#[must_use]
pub fn build_analytical_h_diff_gram_uplo_u(
    model: &SonaV5ModelF64,
    tier: Tier,
    sample_rate_hz: f64,
    is_stereo: bool,
) -> (Vec<f64>, Vec<f64>) {
    let sr = sample_rate_hz.max(44_100.0);
    let dim = tier_basis_dim(tier);
    let n_strips = SonaV5ModelF64::tier_strip_count(tier);
    let bracket = os_rate_bracket_from_sr_hz(sr as f32);
    let table47_idx = decim47_live_table_index(bracket);
    let table63_idx = decim63_master_table_index(bracket);

    let f_hi = H_DIFF_F_HI_HZ.min(0.45 * sr).max(H_DIFF_F_LO_HZ + 100.0);
    let erb_lo = hz_to_erb(H_DIFF_F_LO_HZ);
    let erb_hi = hz_to_erb(f_hi);

    let mut freqs = [0.0_f64; H_DIFF_NUM_BINS];
    let mut os_live = [1.0_f64; H_DIFF_NUM_BINS];
    let mut os_m4 = [1.0_f64; H_DIFF_NUM_BINS];
    for k in 0..H_DIFF_NUM_BINS {
        let t = (k as f64) / ((H_DIFF_NUM_BINS - 1) as f64);
        let erb = erb_lo + t * (erb_hi - erb_lo);
        let f = crate::perceptual::erblet::erb_to_hz(erb).clamp(H_DIFF_F_LO_HZ, f_hi);
        freqs[k] = f;
        os_live[k] =
            eval_hb31_live_zero_phase(f, sr) * eval_decim47_live_zero_phase(f, sr, table47_idx);
        let hb23 = eval_hb23_zero_phase(f, sr);
        os_m4[k] = eval_hb63_master_zero_phase(f, sr)
            * hb23
            * hb23
            * eval_decim63_master_zero_phase(f, sr, table63_idx);
    }
    // Trapezoidal frequency-width quadrature weights matching the broadband `40 Hz..19.5 kHz`
    // linear-frequency Welch integral (`sum_k bin_w[k] == 1.0`).
    let mut bin_w = [0.0_f64; H_DIFF_NUM_BINS];
    let span = (freqs[H_DIFF_NUM_BINS - 1] - freqs[0]).max(1.0);
    bin_w[0] = 0.5 * (freqs[1] - freqs[0]) / span;
    bin_w[H_DIFF_NUM_BINS - 1] =
        0.5 * (freqs[H_DIFF_NUM_BINS - 1] - freqs[H_DIFF_NUM_BINS - 2]) / span;
    for k in 1..(H_DIFF_NUM_BINS - 1) {
        bin_w[k] = 0.5 * (freqs[k + 1] - freqs[k - 1]) / span;
    }

    let build_ch = |ch: usize| -> Vec<f64> {
        let mut diff_re = vec![0.0_f64; dim * H_DIFF_NUM_BINS];
        let mut diff_im = vec![0.0_f64; dim * H_DIFF_NUM_BINS];
        for (k, &f_hz) in freqs.iter().enumerate() {
            let h_refl = eval_t_refl_factor_at_freq(model, tier, f_hz, sr, ch);
            for s in 0..n_strips {
                let base_col = strip_basis_col_offset(s);
                let h2 = eval_strip_28_taps_at_freq(
                    &model.strips[s],
                    f_hz,
                    sr,
                    2,
                    ch,
                    is_stereo,
                    os_live[k],
                );
                let h4 = eval_strip_28_taps_at_freq(
                    &model.strips[s],
                    f_hz,
                    sr,
                    4,
                    ch,
                    is_stereo,
                    os_m4[k],
                );
                for tap in 0..SONA_V5_FEATURES_PER_STRIP {
                    let col = base_col + tap;
                    if col >= dim || col == SONA_V5_G_DI_COL || col == SONA_V5_AUX_COL {
                        continue;
                    }
                    let d_raw = [h2[tap][0] - h4[tap][0], h2[tap][1] - h4[tap][1]];
                    let d = cmul(d_raw, h_refl);
                    diff_re[col * H_DIFF_NUM_BINS + k] = d[0];
                    diff_im[col * H_DIFF_NUM_BINS + k] = d[1];
                }
            }
        }

        let mut gram = vec![0.0_f64; uplo_u_packed_len(dim)];
        for c in 0..dim {
            if c == SONA_V5_G_DI_COL || c == SONA_V5_AUX_COL {
                continue;
            }
            let cr = &diff_re[c * H_DIFF_NUM_BINS..(c + 1) * H_DIFF_NUM_BINS];
            let ci = &diff_im[c * H_DIFF_NUM_BINS..(c + 1) * H_DIFF_NUM_BINS];
            let col_off = uplo_u_index(0, c);
            for r in 0..=c {
                if r == SONA_V5_G_DI_COL || r == SONA_V5_AUX_COL {
                    continue;
                }
                let rr = &diff_re[r * H_DIFF_NUM_BINS..(r + 1) * H_DIFF_NUM_BINS];
                let ri = &diff_im[r * H_DIFF_NUM_BINS..(r + 1) * H_DIFF_NUM_BINS];
                let mut dot = 0.0_f64;
                for k in 0..H_DIFF_NUM_BINS {
                    dot += bin_w[k] * (rr[k] * cr[k] + ri[k] * ci[k]);
                }
                gram[col_off + r] = dot;
            }
        }
        gram
    };

    let h_l = build_ch(0);
    let h_r = if is_stereo { build_ch(1) } else { h_l.clone() };
    (h_l, h_r)
}

/// Projects unlocked `[W_ro,t, G_di]` readouts onto `(G_live + Lambda + lambda_diff * H_diff) w = rhs_live`
/// in `~15 us` without running a `Master 4x` strip extraction (`REQ-5.5 < 0.06 dB` analytical guard).
pub fn solve_h_diff_regularized_varpro_readout(
    src: &SonaV5ModelF64,
    locked_base: &SonaV5ModelF64,
    audio: StereoTrainingPairs<'_>,
    eval_cfg: &SonaV5EvalConfig,
    vp_cfg: &VarProConfig,
    lambda_diff_rel: f64,
) -> Result<Option<SonaV5ModelF64>, TrainError> {
    if eval_cfg.oversample_factor < 2 || eval_cfg.sample_rate_hz > 100_000.0 {
        return Ok(None);
    }
    let n = audio.aligned_len();
    if n <= vp_cfg.warmup_frames + 64 {
        return Ok(None);
    }

    let mut out = src.clone();
    enforce_lower_tier_lock(&mut out, locked_base, eval_cfg.tier);
    snap_tier_to_exact_wire(&mut out, eval_cfg.tier)?;

    let phi_live = extract_v5_basis_matrix_1x(&out, &audio.in_l[..n], &audio.in_r[..n], eval_cfg)?;
    let psi_live = filter_basis_by_t_reflections(&phi_live, &out, eval_cfg);
    let zone_w = DryGuideZoneWeights::build(
        &audio.in_l[..n],
        &audio.in_r[..n],
        &audio.target_l[..n],
        &audio.target_r[..n],
        vp_cfg.warmup_frames,
        eval_cfg.sample_rate_hz,
    );
    let erb_flt = Erb36WhiteningFilter::build(
        &audio.target_l[..n],
        &audio.target_r[..n],
        None,
        vp_cfg.mean_gamma_phase_sq,
        eval_cfg.sample_rate_hz,
    )?;
    let (cur_wl, cur_wr) = pack_model_readout_weights(&out, eval_cfg.tier);
    let locked_prefix = (vp_cfg.unlock_from_col > 0).then_some((
        vp_cfg.unlock_from_col,
        cur_wl.as_slice(),
        cur_wr.as_slice(),
    ));
    let weighted = apply_zone_and_erb_weighting_unlocked(
        &psi_live,
        (&audio.target_l[..n], &audio.target_r[..n]),
        &zone_w,
        &erb_flt,
        vp_cfg.warmup_frames,
        locked_prefix,
    );
    solve_h_diff_from_preweighted_basis(
        &out,
        locked_base,
        &weighted.psi_w,
        &weighted.res_w_l,
        &weighted.res_w_r,
        Some((weighted.target_e_l, weighted.target_e_r)),
        vp_cfg.warmup_frames,
        eval_cfg,
        vp_cfg,
        lambda_diff_rel,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_h_diff_from_preweighted_basis(
    out_pre: &SonaV5ModelF64,
    locked_base: &SonaV5ModelF64,
    psi_w: &crate::solver::varpro::SonaV5BasisMatrix,
    yw_l: &[f64],
    yw_r: &[f64],
    target_e_override: Option<(f64, f64)>,
    warmup_frames: usize,
    eval_cfg: &SonaV5EvalConfig,
    vp_cfg: &VarProConfig,
    lambda_diff_rel: f64,
) -> Result<Option<SonaV5ModelF64>, TrainError> {
    let mut out = out_pre.clone();
    let n = psi_w.num_frames.min(yw_l.len()).min(yw_r.len());
    let dim = psi_w.dim;
    let start_col = vp_cfg.unlock_from_col.min(dim);
    let free_dim = dim - start_col;
    if free_dim == 0 || n <= warmup_frames {
        return Ok(Some(out));
    }

    let is_stereo = (out.header_flags & DNBN_FLAG_STEREO_OUT) != 0;
    let (h_diff_l, h_diff_r) = build_analytical_h_diff_gram_uplo_u(
        &out,
        eval_cfg.tier,
        eval_cfg.sample_rate_hz,
        is_stereo,
    );
    let (cur_wl, cur_wr) = pack_model_readout_weights(&out, eval_cfg.tier);
    let w_start = warmup_frames.min(n);
    let mask_g_di =
        vp_cfg.lock_g_di_zero && start_col <= SONA_V5_G_DI_COL && SONA_V5_G_DI_COL < dim;
    let masked_local = mask_g_di.then(|| SONA_V5_G_DI_COL - start_col);

    let solve_ch = |cols: &[f64],
                    yw: &[f64],
                    target_e_ch_opt: Option<f64>,
                    locked_w: &[f64],
                    h_diff_full: &[f64]|
     -> Result<Vec<f64>, TrainError> {
        let mut res = yw[..n].to_vec();
        if start_col > 0 {
            for (c, &g) in locked_w.iter().enumerate().take(start_col) {
                if g != 0.0 {
                    let col = &cols[c * n..(c + 1) * n];
                    for i in w_start..n {
                        res[i] -= g * col[i];
                    }
                }
            }
        }
        let mut gram = vec![0.0_f64; uplo_u_packed_len(free_dim)];
        let mut rhs = vec![0.0_f64; free_dim];
        let target_e_ch: f64 =
            target_e_ch_opt.unwrap_or_else(|| yw[w_start..n].iter().map(|&v| v * v).sum());
        for c in 0..free_dim {
            if masked_local == Some(c) {
                continue;
            }
            let gc_idx = start_col + c;
            let col_c = &cols[gc_idx * n + w_start..gc_idx * n + n];
            rhs[c] = col_c
                .iter()
                .zip(&res[w_start..n])
                .map(|(&a, &b)| a * b)
                .sum();
            let col_off = uplo_u_index(0, c);
            for r in 0..=c {
                if masked_local == Some(r) {
                    continue;
                }
                let gr_idx = start_col + r;
                let col_r = &cols[gr_idx * n + w_start..gr_idx * n + n];
                let dot: f64 = col_r.iter().zip(col_c).map(|(&a, &b)| a * b).sum();
                gram[col_off + r] = dot;
            }
        }
        // Parseval-exact scaling matching empirical white `40 Hz..19.5 kHz` probe stacking:
        // `(lambda * target_e / ss_in_e) * (ss_in_e * H_diff) == lambda * target_e * H_diff`.
        let h_scale = if lambda_diff_rel > 0.0 && target_e_ch > 1.0e-18 {
            lambda_diff_rel * target_e_ch
        } else {
            0.0
        };
        if h_scale > 0.0 {
            for c in 0..free_dim {
                if masked_local == Some(c) {
                    continue;
                }
                let gc_idx = start_col + c;
                let col_off = uplo_u_index(0, c);
                for r in 0..=c {
                    if masked_local == Some(r) {
                        continue;
                    }
                    let gr_idx = start_col + r;
                    gram[col_off + r] += h_scale * h_diff_full[uplo_u_index(gr_idx, gc_idx)];
                }
                // Cross-term against locked lower-tier weights (`-lambda_diff * H_diff_{free, lock} * w_lock`).
                if start_col > 0 {
                    let mut lock_pen = 0.0_f64;
                    for (r_lk, &wl) in locked_w.iter().enumerate().take(start_col) {
                        if wl != 0.0 {
                            lock_pen += h_diff_full[uplo_u_index(r_lk, gc_idx)] * wl;
                        }
                    }
                    rhs[c] -= h_scale * lock_pen;
                }
            }
        }
        let mut dmax = 0.0_f64;
        for c in 0..free_dim {
            dmax = dmax.max(gram[uplo_u_index(c, c)]);
        }
        let ridge = (dmax * vp_cfg.ridge_rel).max(1.0e-12);
        for c in 0..free_dim {
            gram[uplo_u_index(c, c)] += ridge;
        }
        let mut w_free =
            if let Ok(r_fac) = factorize_uplo_u_cholesky_exact_no_ridge(free_dim, &gram) {
                solve_factorized_uplo_u(free_dim, &r_fac, &rhs)?
            } else {
                solve_uplo_u_cholesky(&gram, &rhs, ridge)?
            };
        if let Some(mc) = masked_local {
            w_free[mc] = 0.0;
        }
        Ok(w_free)
    };

    let w_free_l = solve_ch(
        &psi_w.cols_l,
        yw_l,
        target_e_override.map(|(el, _)| el),
        &cur_wl,
        &h_diff_l,
    )?;
    let w_free_r = if is_stereo && !psi_w.mono_4lane {
        solve_ch(
            &psi_w.cols_r,
            yw_r,
            target_e_override.map(|(_, er)| er),
            &cur_wr,
            &h_diff_r,
        )?
    } else {
        w_free_l.clone()
    };

    let mut wl = cur_wl;
    let mut wr = cur_wr;
    wl[start_col..dim].copy_from_slice(&w_free_l);
    wr[start_col..dim].copy_from_slice(&w_free_r);
    if vp_cfg.lock_g_di_zero && SONA_V5_G_DI_COL < dim {
        wl[SONA_V5_G_DI_COL] = 0.0;
        wr[SONA_V5_G_DI_COL] = 0.0;
    }
    unpack_readout_weights_into_model(&mut out, eval_cfg.tier, &wl, &wr, start_col);
    enforce_lower_tier_lock(&mut out, locked_base, eval_cfg.tier);
    snap_tier_to_exact_wire(&mut out, eval_cfg.tier)?;
    Ok(Some(out))
}

/// Fast `~15 us` analytical `H_diff` parity check regularized directly onto the already-computed
/// `0.30 * Live 2x + 0.70 * Master 4x` dual-rate basis (`psi_dual`) so end-of-tier nonlinear
/// `Master 4x` waveform supervision is never discarded (`REQ-5.5 < 0.06 dB`).
#[allow(clippy::too_many_arguments)]
pub(super) fn try_h_diff_fast_parity_candidate(
    out_pre: &SonaV5ModelF64,
    locked_base: &SonaV5ModelF64,
    psi_dual: &crate::solver::varpro::SonaV5BasisMatrix,
    yw_l: &[f64],
    yw_r: &[f64],
    target_e_override: Option<(f64, f64)>,
    eval_cfg: &SonaV5EvalConfig,
    vp_cfg: &VarProConfig,
    is_stereo_ss: bool,
    unreg_ss: f64,
) -> Option<SonaV5ModelF64> {
    let reg = solve_h_diff_from_preweighted_basis(
        out_pre,
        locked_base,
        psi_dual,
        yw_l,
        yw_r,
        target_e_override,
        0,
        eval_cfg,
        vp_cfg,
        H_DIFF_DEFAULT_REL_WEIGHT,
    )
    .ok()??;
    let hdiff_ss = super::eval_small_signal_live_master_parity_db(
        &reg,
        eval_cfg.tier,
        eval_cfg.sample_rate_hz,
        eval_cfg.oversample_factor,
        is_stereo_ss,
    )
    .unwrap_or(unreg_ss);
    (hdiff_ss <= 0.055 && hdiff_ss < unreg_ss).then_some(reg)
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::bin::DNBN_FLAG_SINGLE_INPUT;

    use crate::solver::booster::set_strip_unity_passthrough;
    use crate::solver::eval::eval_v5_model_forward;

    use super::super::eval_small_signal_live_master_parity_db;
    use super::*;

    #[test]
    fn test_analytical_h_diff_gram_is_psd_zeros_g_di_and_enforces_req55_below_006db() {
        let sr = 48_000.0;
        let mut model = SonaV5ModelF64::new(sr);
        model.oversample_factor = 2;
        model.header_flags = DNBN_FLAG_SINGLE_INPUT;
        set_strip_unity_passthrough(&mut model.strips[0]);
        model.strips[0].stages_l[0].log2_fc_hz = [13.8; 4];
        model.strips[0].stages_l[0].k = [1.8; 4];
        model.strips[0].stages_l[0].c_lp = [-0.2; 4];
        model.strips[0].stages_l[0].c_u = [0.75; 4];
        model.strips[0].stages_s[0].drive = [1.1, 2.0, 3.2, 5.0];
        model.strips[0].stages_s[0].lin_mix = [0.02, 0.0, 0.0, 0.0];
        model.strips[0].w_ro_lr[0][16] = 0.55;
        model.strips[0].w_ro_lr[1][16] = 0.55;
        snap_tier_to_exact_wire(&mut model, Tier::Lite).unwrap();

        let (h_l, h_r) = build_analytical_h_diff_gram_uplo_u(&model, Tier::Lite, sr, false);
        let dim = tier_basis_dim(Tier::Lite);
        assert_eq!(h_l.len(), uplo_u_packed_len(dim));
        assert_eq!(h_l, h_r);

        // `G_di` (`col = 28`) and `AUX` (`col = 29`) must be strictly `0.0` (exact dual-rate parity).
        for r in 0..dim {
            let idx_g = if r <= SONA_V5_G_DI_COL {
                uplo_u_index(r, SONA_V5_G_DI_COL)
            } else {
                uplo_u_index(SONA_V5_G_DI_COL, r)
            };
            assert_eq!(h_l[idx_g], 0.0, "G_di row/col {r} in H_diff must be 0.0");
            let idx_a = uplo_u_index(r, SONA_V5_AUX_COL);
            assert_eq!(h_l[idx_a], 0.0, "AUX row/col {r} in H_diff must be 0.0");
        }
        // Strip tap diagonals must be strictly non-negative and non-zero for active HF-warped lanes.
        let mut active_diag_sum = 0.0_f64;
        for c in 0..SONA_V5_FEATURES_PER_STRIP {
            let d = h_l[uplo_u_index(c, c)];
            assert!(d >= 0.0 && d.is_finite());
            active_diag_sum += d;
        }
        assert!(
            active_diag_sum > 1.0e-5,
            "H_diff must detect HF Live2x/Master4x discrepancy"
        );

        // Regularizing Live 2x VarPro with analytical `H_diff` clears `REQ-5.5 < 0.06 dB` without
        // needing a `Master 4x` strip extraction pass!
        let n = 2_048;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.45 * (TAU * 230.0 * t).sin()
                    + 0.30 * (TAU * 1_150.0 * t).cos()
                    + 0.20 * (TAU * 4_400.0 * t).sin()
            })
            .collect();
        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 2,
            ..SonaV5EvalConfig::default()
        };
        let y_ref = eval_v5_model_forward(&model, &dry, &dry, &eval_cfg).unwrap();
        let mut probe = model.clone();
        probe.strips[0].w_ro_lr = [[0.0; 28]; 2];
        probe.g_di_lr = [0.0; 2];
        let vp_cfg = VarProConfig {
            warmup_frames: 64,
            ridge_rel: 1.0e-6,
            mean_gamma_phase_sq: 0.95,
            alternating_rounds: 1,
            gauss_seidel_polish: true,
            unlock_from_col: 0,
            lock_g_di_zero: true,
        };
        let reg = solve_h_diff_regularized_varpro_readout(
            &probe,
            &probe,
            StereoTrainingPairs {
                in_l: &dry,
                in_r: &dry,
                target_l: &y_ref.out_l,
                target_r: &y_ref.out_r,
            },
            &eval_cfg,
            &vp_cfg,
            H_DIFF_DEFAULT_REL_WEIGHT,
        )
        .unwrap()
        .expect("h_diff regularized readout");
        let ss_db = eval_small_signal_live_master_parity_db(&reg, Tier::Lite, sr, 2, false)
            .expect("small-signal parity");
        assert!(
            ss_db < 0.06,
            "H_diff regularized VarPro must clear REQ-5.5 < 0.06 dB, got {ss_db:.4} dB"
        );
    }
}
