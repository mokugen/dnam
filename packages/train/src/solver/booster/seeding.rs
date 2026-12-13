//! Residual ERB peak seeding, multi-stage strip topology initialization, and mode-matched
//! `Master 4x` (`HB63 + z^-1@2x + HB23 + Box2`, `REQ-5.5`) `VarPro` readout projection & dual-mode
//! UATT evaluation helpers for the Constructive Strip Booster (`ADR-0030`,
//! `ref[train.pipeline.joint-qat-monotone-and-stat]`).

mod stagger_d;

use core::f64::consts::{PI, TAU};

pub use stagger_d::{
    SEEDED_M_INTERIOR_DIAG, STAGGERED_D_DEFAULT_KNEE, STAGGERED_D_DEFAULT_L_SCALE,
    STAGGERED_D_DEFAULT_THETA_LIN, STAGGERED_D_TAU_INV_HZ, STAGGERED_D_TAU_SECONDS,
    seed_staggered_dynamic_stage, seed_strip_staggered_m_and_d,
};

use dnam_kernels::{OS_RATE_THRESH_192K_352K8_HZ, SONA_V5_MASTER_4X_PDC};
use dnam_vm::bin::{DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT, DnamBinView};
use dnam_vm::{SonaVm, Tier};

use crate::error::TrainError;
use crate::losses::fft::Radix2FftPlan;
use crate::math::DefaultMathBackend;
use crate::perceptual::erblet::{N_ERB_BANDS, erb_to_hz};
use crate::perceptual::uatt::{UattEvaluator, UattTierSummary};
use crate::solver::eval::hb31::{CORE_PDC_BYPASS_1X, CORE_PDC_LIVE_2X};
use crate::solver::eval::{SonaV5EvalConfig, eval_v5_model_forward};
use crate::solver::model::{
    SonaV5ModelF64, SonaV5StripF64, StereoTrainingPairs, encode_v5_model_to_dnam_bin,
};
use crate::solver::varpro::{
    VarProConfig, extract_v5_basis_matrix_master4x, solve_alternating_monic_varpro,
};
use crate::solver::vector_fit::{ErbSpectrum2048, ErbVectorFitResult, hz_to_erb};

use super::wire_snap::{
    enforce_lower_tier_lock, set_strip_unity_passthrough, set_strip_unity_passthrough_with_gain,
    snap_tier_to_exact_wire,
};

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
    let l4_fc = (2.6 * post_fc).clamp(3_200.0, 12_000.0);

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
    strip.w_ro_lr = [[0.0; 24]; 2];
}

/// Initializes a broadband modulatable `Strip 0` (`c_u = 1.0, c_lp = 0.0, c_bp = 0.0` flat
/// pass-through at `StarCenter` with octave-spaced `L_0..L_4` SVF basis poles and active
/// `lin_mix = 0.0` multi-regime `PolyADAA1` `S_0` drives `[0.15, 0.45, 1.15, 2.60]`).
///
/// Paired with Pass-1 BLA `Node 2` on parametric (`P > 0`) models whose `StarCenter` response is
/// broadband or mildly nonlinear, this preserves step-0 full-band spectral fidelity while keeping
/// `Atom S` (`z_stage_s_drive`), `Atom D` (`z_stage_d_bias`), and `L_2`/`L_4` `(LP, BP, u)` SVF
/// basis taps active for `Stage C` `GRA(u)` modulation (`ADR-0030`, `REQ-1.6`).
pub(super) fn seed_broadband_modulatable_strip(strip: &mut SonaV5StripF64, sample_rate_hz: f64) {
    *strip = SonaV5StripF64::identity();
    seed_strip_staggered_m_and_d(strip);
    strip.w_in_mid = [1.0, 1.0, 1.0, 1.0];
    strip.w_in_side = [1.0, 1.0, 1.0, 1.0];

    let max_fc = (0.38 * sample_rate_hz).max(2_000.0);
    let stage_fcs_hz: [[f64; 4]; 5] = [
        [90.0, 280.0, 900.0, 2_800.0],
        [160.0, 520.0, 1_700.0, 5_500.0],
        [250.0, 950.0, 3_400.0, 9_500.0],
        [350.0, 1_200.0, 4_200.0, 11_000.0],
        [450.0, 1_600.0, 5_600.0, 13_500.0],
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

    let s0_drives = [0.15_f64, 0.45, 1.15, 2.60];
    for l in 0..4 {
        strip.stages_s[0].drive[l] = s0_drives[l];
        strip.stages_s[0].g_even[l] = 0.0;
        strip.stages_s[0].wf_mix[l] = 0.0;
        strip.stages_s[0].lin_mix[l] = 0.0;
        for stage in &mut strip.stages_s[1..4] {
            stage.drive[l] = 1.0;
            stage.g_even[l] = 0.0;
            stage.wf_mix[l] = 0.0;
            stage.lin_mix[l] = 1.0;
        }
    }
    strip.w_ro_lr = [[0.0; 24]; 2];
}

/// Initializes a pure linear (`lin_mix = 1.0`) 5-stage cascaded TPT-SVF strip (`L_0..L_4`, zero
/// direct tap) from the dominant spectral passband `(f_lo, f_peak, f_hi)` of `spec` (`|H_BLA|`).
/// Used algebraically when `g_0` vanishes (zero-direct-tap steep bandpass/stopband systems where
/// monic `Node 2` cannot cancel lag-0 without exceeding wire bounds).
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

    // 4 complementary zero-direct-tap linear cascaded SVF lanes (10 poles total with L_4):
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
    for l in 0..4 {
        strip.stages_l[4].log2_fc_hz[l] = l4_fcs[l].log2();
        strip.stages_l[4].k[l] = k0;
    }
    strip.w_ro_lr = [[0.0; 24]; 2];
}

/// Evaluates a wire-snapped `SonaV5ModelF64` at `tier` through `SonaVm` in `Master 4x`
/// (`offline_bounce = true`, `REQ-5.5`), aligned to the unpadded physical target window
/// (`[pdc_master..n]` vs `target[CORE_PDC_LIVE_2X..CORE_PDC_LIVE_2X + (n - pdc_master)]`) when
/// `uatt_master` is provided, avoiding both pre-PDC ringing and trailing zero-padding edge bias.
pub(super) fn eval_master4x_aligned_uatt(
    model: &SonaV5ModelF64,
    tier: Tier,
    dry_l: &[f64],
    dry_r: &[f64],
    sample_rate_hz: f64,
    oversample_factor: u16,
    uatt_master: Option<&UattEvaluator>,
) -> Option<UattTierSummary> {
    if oversample_factor < 2 {
        return None;
    }
    let uatt = uatt_master?;
    let bin = encode_v5_model_to_dnam_bin(model, tier).ok()?;
    let view = DnamBinView::parse(&bin).ok()?;
    let mut vm =
        SonaVm::<DefaultMathBackend>::from_view_owned(&view, tier, sample_rate_hz as f32, true)
            .ok()?;
    let pdc_master = vm.get_latency_samples();
    let n = dry_l.len().min(dry_r.len());
    if pdc_master < CORE_PDC_LIVE_2X || n <= pdc_master {
        return None;
    }
    let n_m4 = n - pdc_master;
    let in_l: Vec<f32> = dry_l[..n].iter().map(|&v| v as f32).collect();
    let in_r: Vec<f32> = dry_r[..n].iter().map(|&v| v as f32).collect();
    let mut out_l = vec![0.0_f32; n];
    let mut out_r = vec![0.0_f32; n];
    vm.process_block(&in_l, &in_r, &mut out_l, &mut out_r)
        .ok()?;
    let yl: Vec<f64> = out_l[pdc_master..pdc_master + n_m4]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let yr: Vec<f64> = out_r[pdc_master..pdc_master + n_m4]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    uatt.evaluate(tier, &yl, &yr, false).ok()
}

/// Projects `model`'s newly unlocked linear readouts (`unlock_from_col..`) onto the exact
/// `Master 4x` (`DECIM63_MASTER + z^-1@2x + HB23 + Box2`, `PDC = 38`) basis via `VarPro`,
/// time-aligned to `Live 2x`-PDC training targets (`delta_pdc = 38 - 20 = 18`), then enforces
/// lower-tier lock and exact wire-snapping (`REQ-5.5`, `REQ-5.6`).
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_master4x_varpro_readout(
    src: &SonaV5ModelF64,
    locked_base: &SonaV5ModelF64,
    dry_l: &[f64],
    dry_r: &[f64],
    target_l: &[f64],
    target_r: &[f64],
    eval_cfg: &SonaV5EvalConfig,
    vp_cfg: &VarProConfig,
) -> Result<Option<SonaV5ModelF64>, TrainError> {
    if eval_cfg.oversample_factor < 2 || eval_cfg.sample_rate_hz > 100_000.0 {
        return Ok(None);
    }
    let delta_pdc = SONA_V5_MASTER_4X_PDC.saturating_sub(CORE_PDC_LIVE_2X);
    let n = dry_l
        .len()
        .min(dry_r.len())
        .min(target_l.len())
        .min(target_r.len());
    if n <= delta_pdc + vp_cfg.warmup_frames + 64 {
        return Ok(None);
    }
    let mut tl_shift = vec![0.0_f64; n];
    let mut tr_shift = vec![0.0_f64; n];
    tl_shift[delta_pdc..n].copy_from_slice(&target_l[..n - delta_pdc]);
    tr_shift[delta_pdc..n].copy_from_slice(&target_r[..n - delta_pdc]);

    let mut out = src.clone();
    enforce_lower_tier_lock(&mut out, locked_base, eval_cfg.tier);
    snap_tier_to_exact_wire(&mut out, eval_cfg.tier)?;
    let phi_m4 = extract_v5_basis_matrix_master4x(&out, &dry_l[..n], &dry_r[..n], eval_cfg)?;
    let mut vp_m4 = *vp_cfg;
    vp_m4.warmup_frames = vp_cfg.warmup_frames + delta_pdc;
    let _ = solve_alternating_monic_varpro(
        &mut out,
        &phi_m4,
        StereoTrainingPairs {
            in_l: &dry_l[..n],
            in_r: &dry_r[..n],
            target_l: &tl_shift,
            target_r: &tr_shift,
        },
        eval_cfg,
        &vp_m4,
        false,
    )?;
    enforce_lower_tier_lock(&mut out, locked_base, eval_cfg.tier);
    snap_tier_to_exact_wire(&mut out, eval_cfg.tier)?;
    Ok(Some(out))
}

/// Combined dual-mode (`Live 2x` + `Master 4x`, `REQ-5.5`) UATT composite score preventing
/// upper tiers from overfitting `Live 2x` half-band/ADAA1 droop at the expense of `Master 4x`.
#[inline]
pub(super) fn dual_mode_score(
    live: &UattTierSummary,
    master: Option<&UattTierSummary>,
    is_stereo: bool,
) -> f64 {
    let s_live = live.composite_score(is_stereo, false);
    if let Some(m) = master {
        let s_master = m.composite_score(is_stereo, false);
        0.25 * s_live + 0.75 * s_master
    } else {
        s_live
    }
}

/// Applies a factorizable Pass-1 [`ErbVectorFitResult`] onto `model`'s `Node 2` acoustic arrays
/// and configures `Strip 0` as a unity-passthrough gain carrier (`g0_lr`).
pub(super) fn apply_factorizable_fit_to_model(
    model: &mut SonaV5ModelF64,
    fit: &ErbVectorFitResult,
) {
    if !fit.g0_factorizable {
        return;
    }
    for (i, &v) in fit.t_dense_l.iter().enumerate().take(model.t_dense_l.len()) {
        model.t_dense_l[i] = v;
    }
    for (i, &v) in fit.t_dense_r.iter().enumerate().take(model.t_dense_r.len()) {
        model.t_dense_r[i] = v;
    }
    for (i, &b) in fit.l_modal.iter().enumerate().take(model.l_modal.len()) {
        model.l_modal[i] = b;
    }
    for (i, &t) in fit
        .t_sparse_er
        .iter()
        .enumerate()
        .take(model.t_sparse_er.len())
    {
        model.t_sparse_er[i] = t;
    }
    set_strip_unity_passthrough_with_gain(&mut model.strips[0], fit.g0_lr);
    model.g_di_lr = [0.0, 0.0];
}

/// Divides `spec`'s complex `H_BLA` bins (`h_l`, `h_r`) by the exact PDC-aligned `1x` transfer
/// function $H_{\text{core,unity}}(e^{j\omega})$ of a wire-snapped unity-passthrough `Strip 0`
/// (`HB31_LIVE` + `ADAA1` linear bypass + `DECIM47_LIVE` + `fp16` `W_ro` partition of unity),
/// smoothly tapering back to $1 + 0j$ across `[20.2, 21.4] kHz` (`[0.421, 0.446] f_s`) so
/// `Strip 0 -> Node 2` cancels `DECIM47` inverse-sinc passband ripple across `0..20 kHz` without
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
    let use_sharp3 = m_core == 1 && (sr as f32) > OS_RATE_THRESH_192K_352K8_HZ;
    let pdc = if m_core == 2 {
        CORE_PDC_LIVE_2X
    } else if use_sharp3 {
        CORE_PDC_BYPASS_1X
    } else {
        2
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

/// Runs Pass-1 `< 5 ms` ERB Vector Fitting (either from a precomputed `ErbSpectrum2048` or from
/// PDC-aligned `aligned` audio), compensating `H_BLA` for unity-passthrough `Strip 0`
/// (`HB31_LIVE`/`DECIM47_LIVE` + `fp16` `W_ro`) ripple whenever `g0_factorizable`.
pub(super) fn seed_pass1_acoustic_spectrum_and_model(
    model: &mut SonaV5ModelF64,
    precomputed_bla_spec: Option<&ErbSpectrum2048>,
    full: StereoTrainingPairs<'_>,
    aligned: StereoTrainingPairs<'_>,
    vf_lite_cfg: &crate::solver::vector_fit::ErbVectorFitConfig,
) -> Result<(ErbSpectrum2048, ErbVectorFitResult), TrainError> {
    let sr = model.sample_rate_hz;
    let os = model.oversample_factor;
    let flags = model.header_flags;
    if let Some(pre_spec) = precomputed_bla_spec {
        let comp_spec = compensate_spec_for_unity_core_response(pre_spec, sr, os, flags)?;
        let fit = crate::solver::vector_fit::fit_acoustic_erb_vector_fit(&comp_spec, vf_lite_cfg)?;
        if fit.g0_factorizable {
            apply_factorizable_fit_to_model(model, &fit);
            Ok((comp_spec, fit))
        } else {
            Ok((pre_spec.clone(), fit))
        }
    } else {
        let raw_spec = crate::solver::vector_fit::estimate_erb_bla_spectrum_with_framing(
            aligned.in_l,
            aligned.in_r,
            aligned.target_l,
            aligned.target_r,
            sr,
            crate::solver::vector_fit::NUM_ERB_VF_BINS,
            vf_lite_cfg.bla_framing.as_ref(),
        )?;
        let mut fit = crate::solver::vector_fit::seed_v5_acoustic_and_temporal_from_audio(
            model,
            full.in_l,
            full.in_r,
            full.target_l,
            full.target_r,
            vf_lite_cfg,
        )?;
        if fit.g0_factorizable {
            let comp_spec = compensate_spec_for_unity_core_response(&raw_spec, sr, os, flags)?;
            let mut fit_comp =
                crate::solver::vector_fit::fit_acoustic_erb_vector_fit(&comp_spec, vf_lite_cfg)?;
            if fit_comp.g0_factorizable {
                fit_comp.op_t_delay_seeds_48k = fit.op_t_delay_seeds_48k;
                fit_comp.ssm_lfo_seed = fit.ssm_lfo_seed;
                apply_factorizable_fit_to_model(model, &fit_comp);
                fit = fit_comp;
                return Ok((comp_spec, fit));
            }
        }
        Ok((raw_spec, fit))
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
                num_l_modal: 8,
                num_t_dense: 32,
                max_sparse_er: 0,
                ..ErbVectorFitConfig::default()
            },
        )
        .unwrap();
        assert!(fit.g0_factorizable);
        let mut model = SonaV5ModelF64::new(sr);
        model.oversample_factor = 2;
        model.header_flags = DNBN_FLAG_STEREO_OUT | DNBN_FLAG_SINGLE_INPUT;
        apply_factorizable_fit_to_model(&mut model, &fit);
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
            err_db < 0.025,
            "Expected compensated unity-core + Node 2 ripple < 0.025 dB at 15.5 kHz, got {err_db:.4} dB"
        );
    }

    #[test]
    fn test_seed_broadband_modulatable_strip_preserves_nonlinear_atom_s_and_svf_basis() {
        let mut strip = SonaV5StripF64::identity();
        seed_broadband_modulatable_strip(&mut strip, 48_000.0);
        assert_eq!(strip.w_in_mid, [1.0; 4]);
        assert_eq!(strip.w_in_side, [1.0; 4]);
        assert_eq!(strip.stages_s[0].lin_mix, [0.0; 4]);
        assert!(
            strip.stages_s[0]
                .drive
                .windows(2)
                .all(|w| w[0] > 0.0 && w[0] < w[1])
        );
        for st in &strip.stages_l {
            assert_eq!(st.c_u, [1.0; 4]);
            assert_eq!(st.c_lp, [0.0; 4]);
            assert_eq!(st.c_bp, [0.0; 4]);
            assert!(st.log2_fc_hz.windows(2).all(|w| w[0] < w[1]));
        }
    }
}
