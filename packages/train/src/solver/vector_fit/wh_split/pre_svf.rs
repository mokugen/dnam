//! ZDF `TPT-SVF` pre-filter (`Strip 0` `L_0` and 2-stage `L_0 -> L_1`) warm-start seeding from
//! factorized causal minimum-phase pre-clip spectrum $\hat{H}_{\text{pre,mp}}(\omega)$
//! (`ADR-0030`, `ref[train.pipeline.physics-probe]`).

use core::f64::consts::PI;

use dnam_kernels::{MAX_LTV_TPT_K_BASE, MIN_TPT_G};

use crate::linalg::solve_uplo_u_cholesky;
use crate::solver::model::{MAX_LOG2_FC_HZ, MIN_LOG2_FC_HZ, SonaV5StripF64, StripLStageF64};
use crate::solver::vector_fit::erb_grid::ErbSpectrum2048;
use crate::solver::vector_fit::sk_solver::{POST_MODAL_MAX_K, relocate_poles_vector_fitting};

use super::cdiv_reg;

/// Fits a unit-peak-normalized ZDF `TPT-SVF` pre-filter (`log2_fc_hz, k, c_u, c_bp, c_lp`) at
/// core rate `sample_rate_hz * oversample_factor` to `pre_spec` and writes it onto `strip.stages_l[0]`
/// so all 4 saturator lanes of `S_0` receive $\hat{H}_{\text{pre}} u$ at step 0 (`ADR-0030`).
pub fn seed_strip_l0_from_pre_spectrum(
    strip: &mut SonaV5StripF64,
    pre_spec: &ErbSpectrum2048,
    sample_rate_hz: f64,
    oversample_factor: u16,
) {
    let f_s_core = sample_rate_hz.max(8_000.0) * f64::from(oversample_factor.max(1));
    if let Some((freqs, h_avg, w_sub)) = subsample_pre_spec(pre_spec)
        && let Some(p0) =
            relocate_poles_vector_fitting(&freqs, &h_avg, &w_sub, f_s_core, 1, 5).first()
    {
        let ones = vec![[1.0_f64, 0.0]; freqs.len()];
        if let Some(st0) = solve_weighted_svf_numerator(
            &freqs,
            &h_avg,
            &w_sub,
            &ones,
            p0.log2_fc_hz,
            p0.k,
            f_s_core,
        ) {
            strip.stages_l[0] = normalize_svf_stage_peak(st0, &freqs, f_s_core);
        }
    }
}

/// Fits a joint 2-biquad (`4`-pole) ZDF `TPT-SVF` pre-filter cascade onto `L_0 -> L_1` via joint
/// 2-pair Sanathanan–Koerner pole relocation + alternating bilinear `3x3` WLS numerator projection,
/// setting `S_0` to linear bypass (`lin_mix = 1.0`) and `S_1` as the primary nonlinear waveshaper.
pub fn seed_strip_two_stage_pre_cascade(
    strip: &mut SonaV5StripF64,
    pre_spec: &ErbSpectrum2048,
    sample_rate_hz: f64,
    oversample_factor: u16,
) {
    let f_s_core = sample_rate_hz.max(8_000.0) * f64::from(oversample_factor.max(1));
    let Some((freqs, h_avg, w_sub)) = subsample_pre_spec(pre_spec) else {
        return;
    };
    let poles = relocate_poles_vector_fitting(&freqs, &h_avg, &w_sub, f_s_core, 2, 6);
    if poles.is_empty() {
        return;
    }
    if poles.len() == 1 {
        seed_strip_l0_from_pre_spectrum(strip, pre_spec, sample_rate_hz, oversample_factor);
        return;
    }

    let (p0, p1) = (&poles[0], &poles[1]);
    let n = freqs.len();
    let mut h1_vec = vec![[1.0_f64, 0.0]; n];
    let mut st0 = StripLStageF64::identity();
    let mut st1 = StripLStageF64::identity();

    for _alt in 0..5 {
        let Some(next0) = solve_weighted_svf_numerator(
            &freqs,
            &h_avg,
            &w_sub,
            &h1_vec,
            p0.log2_fc_hz,
            p0.k,
            f_s_core,
        ) else {
            break;
        };
        st0 = normalize_svf_stage_peak(next0, &freqs, f_s_core);
        let h0_vec: Vec<[f64; 2]> = freqs
            .iter()
            .map(|&f| eval_svf_lane_at_freq(&st0, 0, f, f_s_core))
            .collect();
        let Some(next1) = solve_weighted_svf_numerator(
            &freqs,
            &h_avg,
            &w_sub,
            &h0_vec,
            p1.log2_fc_hz,
            p1.k,
            f_s_core,
        ) else {
            break;
        };
        st1 = normalize_svf_stage_peak(next1, &freqs, f_s_core);
        h1_vec = freqs
            .iter()
            .map(|&f| eval_svf_lane_at_freq(&st1, 0, f, f_s_core))
            .collect();
    }

    strip.stages_l[0] = st0;
    strip.stages_l[1] = st1;
    strip.stages_s[1] = strip.stages_s[0];
    strip.stages_s[0].drive = [1.0; 4];
    strip.stages_s[0].lin_mix = [1.0; 4];
    strip.stages_s[0].g_even = [0.0; 4];
    strip.stages_s[0].wf_mix = [0.0; 4];
}

pub(super) fn eval_svf_lane_at_freq(
    stage: &StripLStageF64,
    lane: usize,
    f_hz: f64,
    f_s_core: f64,
) -> [f64; 2] {
    let fc = 2.0_f64
        .powf(stage.log2_fc_hz[lane])
        .clamp(10.0, 0.48 * f_s_core);
    let g = (PI * fc / f_s_core).tan().max(f64::from(MIN_TPT_G));
    let k = stage.k[lane].max(0.01);
    let g2 = g * g;
    let s_im = (PI * f_hz / f_s_core).tan();
    let den = [g2 - s_im * s_im, k * g * s_im];
    let h_bp = cdiv_reg([0.0, g * s_im], den);
    let h_lp = cdiv_reg([g2, 0.0], den);
    [
        stage.c_u[lane] + stage.c_bp[lane] * h_bp[0] + stage.c_lp[lane] * h_lp[0],
        stage.c_bp[lane] * h_bp[1] + stage.c_lp[lane] * h_lp[1],
    ]
}

#[allow(clippy::type_complexity)]
fn subsample_pre_spec(pre_spec: &ErbSpectrum2048) -> Option<(Vec<f64>, Vec<[f64; 2]>, Vec<f64>)> {
    let m = pre_spec
        .freqs_hz
        .len()
        .min(pre_spec.h_l.len())
        .min(pre_spec.h_r.len())
        .min(pre_spec.weights.len());
    if m < 16 {
        return None;
    }
    let stride = (m / 256).max(1);
    let mut freqs = Vec::with_capacity(260);
    let mut h_avg = Vec::with_capacity(260);
    let mut w_sub = Vec::with_capacity(260);
    for i in (0..m).step_by(stride) {
        freqs.push(pre_spec.freqs_hz[i]);
        h_avg.push([
            0.5 * (pre_spec.h_l[i][0] + pre_spec.h_r[i][0]),
            0.5 * (pre_spec.h_l[i][1] + pre_spec.h_r[i][1]),
        ]);
        w_sub.push(pre_spec.weights[i].max(1.0e-4));
    }
    Some((freqs, h_avg, w_sub))
}

fn solve_weighted_svf_numerator(
    freqs: &[f64],
    h_target: &[[f64; 2]],
    weights: &[f64],
    partner_h: &[[f64; 2]],
    raw_log2_fc_hz: f64,
    raw_k: f64,
    f_s_core: f64,
) -> Option<StripLStageF64> {
    let fc_hz = 2.0_f64.powf(raw_log2_fc_hz).clamp(25.0, 0.42 * f_s_core);
    let k_val = raw_k.clamp(
        0.15,
        f64::from(MAX_LTV_TPT_K_BASE).min(f64::from(POST_MODAL_MAX_K)),
    );
    let g = (PI * fc_hz / f_s_core).tan().max(f64::from(MIN_TPT_G));
    let g2 = g * g;

    let mut gram = [0.0_f64; 6];
    let mut rhs = [0.0_f64; 3];
    for (i, &f) in freqs.iter().enumerate() {
        let w = weights[i];
        let p = partner_h[i];
        let s_im = (PI * f / f_s_core).tan();
        let den = [g2 - s_im * s_im, k_val * g * s_im];
        let h_bp = cdiv_reg([0.0, g * s_im], den);
        let h_lp = cdiv_reg([g2, 0.0], den);
        let raw_b = [[1.0, 0.0], h_bp, h_lp];
        let mut b_re = [0.0_f64; 3];
        let mut b_im = [0.0_f64; 3];
        for c in 0..3 {
            b_re[c] = p[0] * raw_b[c][0] - p[1] * raw_b[c][1];
            b_im[c] = p[0] * raw_b[c][1] + p[1] * raw_b[c][0];
        }
        for col in 0..3 {
            let base = (col * (col + 1)) / 2;
            for row in 0..=col {
                gram[base + row] += w * (b_re[row] * b_re[col] + b_im[row] * b_im[col]);
            }
            rhs[col] += w * (b_re[col] * h_target[i][0] + b_im[col] * h_target[i][1]);
        }
    }
    let coeffs = solve_uplo_u_cholesky(&gram, &rhs, 1.0e-8).ok()?;
    let log2_fc = fc_hz.log2().clamp(MIN_LOG2_FC_HZ, MAX_LOG2_FC_HZ);
    Some(StripLStageF64 {
        log2_fc_hz: [log2_fc; 4],
        k: [k_val; 4],
        c_lp: [coeffs[2]; 4],
        c_bp: [coeffs[1]; 4],
        c_u: [coeffs[0]; 4],
        env_w_g: [0.0; 4],
        env_w_k: [0.0; 4],
        p_w_g: [0.0; 4],
    })
}

fn normalize_svf_stage_peak(
    mut stage: StripLStageF64,
    freqs: &[f64],
    f_s_core: f64,
) -> StripLStageF64 {
    let mut peak_sq = 0.0_f64;
    for &f in freqs {
        if (35.0..=18_000.0).contains(&f) {
            let h = eval_svf_lane_at_freq(&stage, 0, f, f_s_core);
            peak_sq = peak_sq.max(h[0] * h[0] + h[1] * h[1]);
        }
    }
    let peak = peak_sq.sqrt();
    if peak.is_finite() && peak >= 1.0e-4 {
        let inv = 1.0 / peak;
        for l in 0..4 {
            stage.c_u[l] = (stage.c_u[l] * inv).clamp(-4.0, 4.0);
            stage.c_bp[l] = (stage.c_bp[l] * inv).clamp(-4.0, 4.0);
            stage.c_lp[l] = (stage.c_lp[l] * inv).clamp(-4.0, 4.0);
        }
    }
    stage
}

#[cfg(test)]
mod tests {
    use crate::solver::vector_fit::erb_grid::build_erb_frequency_grid;

    use super::super::complex_ln_mag;
    use super::*;

    #[test]
    fn test_two_stage_pre_cascade_fits_four_pole_hpf_plus_notch() {
        let sr = 48_000.0;
        let f_core = sr * 2.0;
        let freqs = build_erb_frequency_grid(sr, 256);
        let biquad = |f_hz: f64, fc: f64, k: f64, cu: f64, cbp: f64, clp: f64| -> [f64; 2] {
            let g = (PI * fc / f_core).tan();
            let g2 = g * g;
            let s_im = (PI * f_hz / f_core).tan();
            let den = [g2 - s_im * s_im, k * g * s_im];
            let bp = cdiv_reg([0.0, g * s_im], den);
            let lp = cdiv_reg([g2, 0.0], den);
            [cu + cbp * bp[0] + clp * lp[0], cbp * bp[1] + clp * lp[1]]
        };
        let cmul =
            |a: [f64; 2], b: [f64; 2]| [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
        let h: Vec<[f64; 2]> = freqs
            .iter()
            .map(|&f| {
                let hp = biquad(f, 360.0, 1.1, 1.0, -1.1, -1.0);
                let notch = biquad(f, 1_100.0, 0.7, 1.0, -0.56, 0.0);
                cmul(hp, notch)
            })
            .collect();
        let spec = ErbSpectrum2048 {
            sample_rate_hz: sr,
            freqs_hz: freqs,
            h_l: h.clone(),
            h_r: h,
            weights: vec![1.0; 256],
            ir_l: Vec::new(),
            ir_r: Vec::new(),
        };
        let mut strip = SonaV5StripF64::identity();
        strip.stages_s[0].drive = [2.4; 4];
        strip.stages_s[0].lin_mix = [0.0; 4];
        seed_strip_two_stage_pre_cascade(&mut strip, &spec, sr, 2);

        assert_eq!(strip.stages_s[0].lin_mix, [1.0; 4]);
        assert_eq!(strip.stages_s[1].drive, [2.4; 4]);
        assert_eq!(strip.stages_s[1].lin_mix, [0.0; 4]);

        let eval_casc = |f: f64| -> f64 {
            let h0 = eval_svf_lane_at_freq(&strip.stages_l[0], 0, f, f_core);
            let h1 = eval_svf_lane_at_freq(&strip.stages_l[1], 0, f, f_core);
            20.0 * complex_ln_mag(cmul(h0, h1)) / core::f64::consts::LN_10
        };
        let db_120 = eval_casc(120.0);
        let db_1100 = eval_casc(1_100.0);
        let db_3500 = eval_casc(3_500.0);
        assert!(db_3500 - db_120 > 12.0, "expected 4-pole bass cut >12 dB");
        assert!(db_3500 - db_1100 > 6.0, "expected mid notch >6 dB");
    }
}
