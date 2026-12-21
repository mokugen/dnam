//! Stage 1 center-free SIMO Multi-Port Circuit-Union board (`Theta_board`) construction
//! (`ADR-0030`, `REQ-1.6`, `REQ-1.9`, `ref[train.pipeline.backbone-trajectory-opt]`,
//! `ref[train.pipeline.control-projection-fit]`).
//!
//! Pools excited `BLA` spectra, unexcited harmonic distortion ratios, GCC-PHAT delays (`1..=6`
//! short-lag `1x` ER + room reflections + echo/comb delays), crest/compression dynamics,
//! `SSM-LFO` rates, `Op-P` probes, and `Pooled Q` staircase indicators across ALL captured stems
//! and sweep windows (degenerating cleanly to `{ReferencePivot}` when `P == 0`). Enforces strict
//! intra-stage lane cutoff ordering, wakes off-center `S_c`/`D_c`/`Op-T`/`Q`/`P` when `ReferencePivot`
//! is clean or dry, enforces the orthogonal `G_di` vs `Strip 0` dry-correlation lock, and seeds
//! `Strip 0` `w_ro_head[0..8]` via `R_s^2`-weighted SVD + tap-mode-orthogonal complement.

mod constraints;

pub use constraints::{SeriesBoardConstraints, probe_series_board_constraints};

use dnam_kernels::{SONA_V5_CELLS_PER_STRIP, SONA_V5_STAGES_L};
use dnam_vm::Tier;
use dnam_vm::bin::DNBN_FLAG_STEREO_OUT;

use crate::error::TrainError;
use crate::losses::fft::{Radix2FftPlan, build_hann_window};
use crate::solver::booster::{
    STAGGERED_D_TAU_INV_HZ, seed_strip_staggered_m_and_d, set_strip_unity_passthrough,
};
use crate::solver::eval::SonaV5EvalConfig;
use crate::solver::model::{MAX_LOG2_FC_HZ, MIN_LOG2_FC_HZ, SonaV5ModelF64};
use crate::solver::pooled::is_op_t_quad_active;
use crate::solver::seeders::{run_cpu_op_p_probe, seed_ssm_lfo_and_shimmer};
use crate::solver::vector_fit::{
    ErbSpectrum2048, ErbVectorFitConfig, NUM_ERB_VF_BINS, build_erb_frequency_grid,
    estimate_erb_bla_spectrum, fit_acoustic_erb_vector_fit, project_coupled_modal_into_strip_l45,
};

use super::ro_head_svd::{
    RoHeadSvdSeedReport, seed_strip_w_ro_head_orthogonal_fallback,
    seed_strip0_w_ro_head_from_off_center_svd,
};
use super::stem::{AfarsControlMeta, AfarsControlStem, compute_board_digest};

/// Minimum octave separation enforced between adjacent intra-stage filter lanes `0 < 1 < 2 < 3`.
pub const MIN_LANE_CUTOFF_GAP_OCT: f64 = 0.25;
/// Dry-wet linear correlation threshold (`R_dry^2 > 0.50`) needed before unlocking parallel `G_di`.
pub(super) const PARALLEL_GDI_MIN_DRY_R2: f64 = 0.50;
/// Minimum across-stem dry-correlation variation confirming a parallel dry/wet blend bus.
pub(super) const PARALLEL_GDI_MIN_DELTA_R2: f64 = 0.15;
/// Minimum base `S_c` drive woken on `Theta_board` when any stem is nonlinear (`Log2Drive` headroom).
const BOARD_WAKE_MIN_S_DRIVE: f64 = 0.75;
/// Probe length cap for fast per-stem physics extraction (`32,768` frames = `0.68 s` at `48 kHz`).
const BOARD_PROBE_MAX_FRAMES: usize = 32_768;

/// Measured label-free physical observables extracted for one control stem (`REQ-1.6`).
#[derive(Clone, Debug)]
pub struct StemPhysicsProfile {
    /// Stem index matching [`AfarsControlStem::stem_index`].
    pub stem_index: u16,
    /// `2048`-bin ERB Best Linear Approximation transfer spectrum `(H_l, H_r)`.
    pub bla_spec: ErbSpectrum2048,
    /// `36`-band ERB log-magnitude summary in dB for fast inter-stem spectral distance.
    pub erb36_mag_db: [f64; 36],
    /// Mean coherence proxy in `[0, 1]` measuring how linearly `dry` predicts `wet`.
    pub linear_coherence: f64,
    /// Unexcited harmonic / nonlinear residual energy fraction in `[0, 1]`.
    pub nonlinear_ratio: f64,
    /// Zero-lag unclipped dry-to-wet squared correlation `R_dry^2` in `[0, 1]`.
    pub dry_corr_r2: f64,
    /// Wet-to-dry crest-factor ratio (`< 0.85` indicates compression/limiting; `> 1.15` gating/expansion).
    pub crest_ratio: f64,
    /// Wet RMS gain relative to dry in dB.
    pub rms_gain_db: f64,
    /// Dominant non-zero GCC-PHAT peak delay in `48 kHz` samples (`0.0` if none).
    pub peak_delay_48k: f64,
    /// GCC-PHAT peak-to-noise ratio (`> 6.0` indicates prominent echo/comb/reflection delay).
    pub delay_strength: f64,
    /// Detected LFO modulation frequency in Hz (`0.0` if static).
    pub lfo_rate_hz: f64,
    /// Modulation depth proxy in `[0, 1]` from envelope sideband energy.
    pub lfo_depth_score: f64,
    /// Zero-order-hold staircase repetition score in `[0, 1]` (high on sample-rate / bit reducers).
    pub zoh_staircase_score: f64,
    /// Whether `Op-P` carrier / pitch / sub-octave probe detected active pitch modulation.
    pub has_pooled_p: bool,
}

/// Configuration for Stage 1 SIMO Circuit-Union board estimation.
#[derive(Clone, Copy, Debug)]
pub struct CircuitUnionBoardConfig {
    /// Target tier (`Lite..Ultra`).
    pub tier: Tier,
    /// Host `1x` sample rate in Hz (`48_000.0` canonical).
    pub sample_rate_hz: f64,
    /// Core oversampling factor (`2` live / `4` master / `1` bypass).
    pub oversample_factor: u16,
    /// Warmup frames skipped during SVD & residual diagnostics.
    pub warmup_frames: usize,
    /// Whether the capture is stereo (`DNBN_FLAG_STEREO_OUT`).
    pub is_stereo: bool,
    /// Ridge regularization for `R_s^2`-weighted `W_ro_head` SVD seeding.
    pub ro_head_ridge_rel: f64,
    /// Optional right-shift PDC offset (`samples`, e.g. `20` for `Live 2x`) already baked into
    /// `stem.target_{l,r}` relative to `stem.dry_{l,r}`, stripped during zero-lag physics probes.
    pub target_pdc_samples: usize,
}

impl Default for CircuitUnionBoardConfig {
    fn default() -> Self {
        Self {
            tier: Tier::Lite,
            sample_rate_hz: 48_000.0,
            oversample_factor: 2,
            warmup_frames: 256,
            is_stereo: true,
            ro_head_ridge_rel: 1.0e-6,
            target_pdc_samples: 0,
        }
    }
}

/// Output of Stage 1 SIMO Multi-Port Circuit-Union board estimation (`Theta_board`).
#[derive(Clone, Debug)]
pub struct CircuitUnionBoardResult {
    /// Frozen circuit-union base board model `Theta_board` (lane-ordered, woken, wire-valid).
    pub board_model: SonaV5ModelF64,
    /// Canonical `32 B` SHA-256 board digest binding `"GRAS"` capsules to `Theta_board`.
    pub board_digest: [u8; 32],
    /// Per-stem measured audio physics profiles (1-to-1 with input `stems`).
    pub stem_profiles: Vec<StemPhysicsProfile>,
    /// Index of the declared (or fallback) `ReferencePivot` stem.
    pub star_idx: usize,
    /// `true` when orthogonal dry-correlation lock authorized a parallel `G_di` dry blend bus.
    pub needs_parallel_gdi: bool,
    /// `true` when any stem exhibited nonlinear harmonic distortion requiring active `S_c`.
    pub has_active_nonlinear: bool,
    /// `true` when any stem exhibited compression/gating/envelope dynamics requiring active `D_c`.
    pub has_active_dynamics: bool,
    /// `true` when any stem exhibited delay/echo/comb/reverb transport requiring active `Op-T`.
    pub has_active_transport: bool,
    /// `true` when any stem exhibited ZOH/bitcrush staircase artifacts requiring active `Pooled Q`.
    pub has_active_quantizer: bool,
    /// `true` when any stem exhibited carrier/pitch/phasor modulation requiring active `Pooled P`.
    pub has_active_pooled_p: bool,
    /// Diagnostic report from `R_s^2`-weighted SVD `Strip 0` `W_ro_head[0..8]` seeding.
    pub ro_head_report: RoHeadSvdSeedReport,
}

fn compute_rms_and_crest(sig: &[f64]) -> (f64, f64) {
    if sig.is_empty() {
        return (0.0, 1.0);
    }
    let mut sum_sq = 0.0_f64;
    let mut peak = 0.0_f64;
    for &x in sig {
        if x.is_finite() {
            sum_sq += x * x;
            peak = peak.max(x.abs());
        }
    }
    let rms = (sum_sq / (sig.len() as f64)).sqrt();
    let crest = if rms > 1.0e-9 { peak / rms } else { 1.0 };
    (rms, crest)
}

fn compute_zoh_staircase_score(wet: &[f64], dry: &[f64]) -> f64 {
    let n = wet.len().min(dry.len());
    if n < 256 {
        return 0.0;
    }
    let (rms_w, _) = compute_rms_and_crest(wet);
    if rms_w < 1.0e-5 {
        return 0.0;
    }
    let eps_flat = 1.0e-4 * rms_w;
    let eps_active = 2.0e-2 * rms_w;
    let mut flat_active = 0_usize;
    let mut total_active = 0_usize;
    for i in 1..n {
        if wet[i].abs() > eps_active && (dry[i] - dry[i - 1]).abs() > 5.0 * eps_flat {
            total_active += 1;
            if (wet[i] - wet[i - 1]).abs() <= eps_flat {
                flat_active += 1;
            }
        }
    }
    if total_active < 64 {
        0.0
    } else {
        (flat_active as f64) / (total_active as f64)
    }
}

fn compute_linear_residual_ratio(dry: &[f64], wet: &[f64]) -> (f64, f64) {
    let n_raw = dry.len().min(wet.len()).min(16_384);
    let target_fft = (n_raw / 4).clamp(256, 2_048);
    let mut n_fft = 256_usize;
    while n_fft * 2 <= target_fft && n_fft * 2 <= 2_048 {
        n_fft *= 2;
    }
    if n_raw < n_fft || n_fft < 256 {
        return (1.0, 0.0);
    }
    let Ok(plan) = Radix2FftPlan::new(n_fft) else {
        return (1.0, 0.0);
    };
    // Squared Hann (`cos^4`) window suppresses spectral sidelobes below -47 dB so unexcited
    // harmonic/IMD bins separate cleanly from pure linear tones even on stationary periodic clips.
    let (hann, _) = build_hann_window(n_fft);
    let win: Vec<f64> = hann.iter().map(|&w| w * w).collect();
    let hop = n_fft / 2;
    let bins = n_fft / 2 + 1;
    let mut s_xx = vec![0.0_f64; bins];
    let mut s_yy = vec![0.0_f64; bins];
    let mut s_xy_re = vec![0.0_f64; bins];
    let mut s_xy_im = vec![0.0_f64; bins];
    let mut x_re = vec![0.0_f64; n_fft];
    let mut x_im = vec![0.0_f64; n_fft];
    let mut y_re = vec![0.0_f64; n_fft];
    let mut y_im = vec![0.0_f64; n_fft];

    let mut segs = 0_usize;
    let mut start = 0_usize;
    while start + n_fft <= n_raw {
        for i in 0..n_fft {
            x_re[i] = dry[start + i] * win[i];
            x_im[i] = 0.0;
            y_re[i] = wet[start + i] * win[i];
            y_im[i] = 0.0;
        }
        plan.fft_in_place(&mut x_re, &mut x_im);
        plan.fft_in_place(&mut y_re, &mut y_im);
        for k in 0..bins {
            let px = x_re[k] * x_re[k] + x_im[k] * x_im[k];
            let py = y_re[k] * y_re[k] + y_im[k] * y_im[k];
            s_xx[k] += px;
            s_yy[k] += py;
            s_xy_re[k] += x_re[k] * y_re[k] + x_im[k] * y_im[k];
            s_xy_im[k] += x_re[k] * y_im[k] - x_im[k] * y_re[k];
        }
        segs += 1;
        start += hop;
    }
    if segs < 2 {
        return (1.0, 0.0);
    }

    let max_px = s_xx[1..(bins - 1)].iter().copied().fold(0.0_f64, f64::max);
    let excited_floor = (max_px * 1.0e-4).max(1.0e-18);

    let mut e_tot = 0.0_f64;
    let mut e_coh = 0.0_f64;
    for k in 1..(bins - 1) {
        let py = s_yy[k];
        if py <= 1.0e-18 {
            continue;
        }
        e_tot += py;
        let px = s_xx[k];
        if px > excited_floor {
            let c2 =
                ((s_xy_re[k] * s_xy_re[k] + s_xy_im[k] * s_xy_im[k]) / (px * py)).clamp(0.0, 1.0);
            e_coh += c2 * py;
        }
    }
    if e_tot <= 1.0e-18 {
        return (1.0, 0.0);
    }
    let coh = (e_coh / e_tot).clamp(0.0, 1.0);
    (coh, (1.0 - coh).clamp(0.0, 1.0))
}

fn summarize_bla_erb36_db(spec: &ErbSpectrum2048) -> [f64; 36] {
    let mut out = [0.0_f64; 36];
    let n = spec.h_l.len().min(spec.h_r.len());
    if n == 0 {
        return out;
    }
    for (b, slot) in out.iter_mut().enumerate() {
        let s = (b * n) / 36;
        let e = (((b + 1) * n) / 36).max(s + 1).min(n);
        let mut pwr = 0.0_f64;
        for i in s..e {
            let hl = spec.h_l[i];
            let hr = spec.h_r[i];
            pwr += 0.5 * (hl[0] * hl[0] + hl[1] * hl[1] + hr[0] * hr[0] + hr[1] * hr[1]);
        }
        let avg = (pwr / ((e - s) as f64)).max(1.0e-12);
        *slot = 10.0 * avg.log10();
    }
    out
}

/// Extracts purely data-driven physical audio observables from one captured control stem
/// (`REQ-1.6`: zero fixture or control-name heuristics).
#[must_use]
pub fn analyze_stem_physics_profile(
    stem: &AfarsControlStem<'_>,
    sample_rate_hz: f64,
    is_stereo: bool,
) -> StemPhysicsProfile {
    analyze_stem_physics_profile_with_pdc(stem, sample_rate_hz, is_stereo, 0)
}

pub(super) fn analyze_stem_physics_profile_with_pdc(
    stem: &AfarsControlStem<'_>,
    sample_rate_hz: f64,
    is_stereo: bool,
    target_pdc_samples: usize,
) -> StemPhysicsProfile {
    let n_total = stem.aligned_len().min(BOARD_PROBE_MAX_FRAMES);
    let pdc = if n_total > target_pdc_samples + 128 {
        target_pdc_samples
    } else {
        0
    };
    let n = n_total - pdc;
    let dl = &stem.dry_l[..n];
    let dr = if is_stereo {
        &stem.dry_r[..n]
    } else {
        &stem.dry_l[..n]
    };
    let tl = &stem.target_l[pdc..pdc + n];
    let tr = if is_stereo {
        &stem.target_r[pdc..pdc + n]
    } else {
        &stem.target_l[pdc..pdc + n]
    };

    let bla_spec = estimate_erb_bla_spectrum(dl, dr, tl, tr, sample_rate_hz, NUM_ERB_VF_BINS)
        .unwrap_or_else(|_| ErbSpectrum2048 {
            sample_rate_hz,
            freqs_hz: build_erb_frequency_grid(sample_rate_hz, NUM_ERB_VF_BINS),
            h_l: vec![[1.0, 0.0]; NUM_ERB_VF_BINS],
            h_r: vec![[1.0, 0.0]; NUM_ERB_VF_BINS],
            weights: vec![1.0; NUM_ERB_VF_BINS],
            ir_l: Vec::new(),
            ir_r: Vec::new(),
        });
    let erb36_mag_db = summarize_bla_erb36_db(&bla_spec);
    let (coh_l, nl_l) = compute_linear_residual_ratio(dl, tl);
    let (coh_r, nl_r) = if is_stereo {
        compute_linear_residual_ratio(dr, tr)
    } else {
        (coh_l, nl_l)
    };
    let linear_coherence = 0.5 * (coh_l + coh_r);
    let nonlinear_ratio = 0.5 * (nl_l + nl_r);

    // Direct zero-lag dry-to-wet correlation R_dry^2.
    let mut dot = 0.0_f64;
    let mut ed = 0.0_f64;
    let mut ew = 0.0_f64;
    for i in 0..n {
        dot += dl[i] * tl[i] + dr[i] * tr[i];
        ed += dl[i] * dl[i] + dr[i] * dr[i];
        ew += tl[i] * tl[i] + tr[i] * tr[i];
    }
    let dry_corr_r2 = if ed > 1.0e-12 && ew > 1.0e-12 {
        ((dot * dot) / (ed * ew)).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let (rms_d, crest_d) = compute_rms_and_crest(dl);
    let (rms_w, crest_w) = compute_rms_and_crest(tl);
    let crest_ratio = if crest_d > 1.0e-6 {
        (crest_w / crest_d).clamp(0.1, 10.0)
    } else {
        1.0
    };
    let rms_gain_db = 20.0 * ((rms_w + 1.0e-9) / (rms_d + 1.0e-9)).log10();

    let (peak_delay_48k, delay_strength) =
        constraints::detect_long_lag_transport_peak(dl, dr, tl, tr, ew, sample_rate_hz);

    // Only run stationary LFO & Op-P carrier probes on stationary stems long enough (>= 256 ms)
    // to resolve sub-4 Hz modulation without manual sweep ramps or short-clip leakage false alarms.
    let (lfo_rate_hz, lfo_depth_score, has_pooled_p) = if !stem.is_sweep && n >= 12_288 {
        let ssm = seed_ssm_lfo_and_shimmer(dl, tl, sample_rate_hz);
        let rate = ssm.lfo_freqs_hz.first().copied().unwrap_or(0.0);
        let max_depth = ssm
            .lfo_depths
            .iter()
            .copied()
            .fold(0.0_f64, |acc, d| acc.max(d.abs()));
        let depth = if rate > 0.05 {
            max_depth.max(ssm.modulation_confidence).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let op_p = run_cpu_op_p_probe(dl, tl, sample_rate_hz);
        (rate, depth, op_p.recommend_op_p || depth > 0.15)
    } else {
        (0.0, 0.0, false)
    };
    let zoh_staircase_score = compute_zoh_staircase_score(tl, dl);

    StemPhysicsProfile {
        stem_index: stem.stem_index,
        bla_spec,
        erb36_mag_db,
        linear_coherence,
        nonlinear_ratio,
        dry_corr_r2,
        crest_ratio,
        rms_gain_db,
        peak_delay_48k,
        delay_strength,
        lfo_rate_hz,
        lfo_depth_score,
        zoh_staircase_score,
        has_pooled_p,
    }
}

/// Enforces strict monotonic intra-stage lane cutoff ordering
/// (`log2_fc[s][0] < log2_fc[s][1] < log2_fc[s][2] < log2_fc[s][3]`) with minimum
/// [`MIN_LANE_CUTOFF_GAP_OCT`] separation across `L_0..L_5` on all active strips, preventing
/// lane-permutation aliasing during per-setting homotopy solves (`ADR-0030`).
pub fn enforce_strict_lane_cutoff_ordering(model: &mut SonaV5ModelF64, tier: Tier) {
    let n_strips = SonaV5ModelF64::tier_strip_count(tier);
    for s in 0..n_strips {
        for st in 0..SONA_V5_STAGES_L {
            let ls = &mut model.strips[s].stages_l[st];
            let mut order = [0_usize, 1, 2, 3];
            order.sort_by(|&a, &b| ls.log2_fc_hz[a].total_cmp(&ls.log2_fc_hz[b]));
            let old = *ls;
            for (dst_l, &src_l) in order.iter().enumerate() {
                ls.log2_fc_hz[dst_l] = old.log2_fc_hz[src_l].clamp(MIN_LOG2_FC_HZ, MAX_LOG2_FC_HZ);
                ls.k[dst_l] = old.k[src_l];
                ls.c_lp[dst_l] = old.c_lp[src_l];
                ls.c_bp[dst_l] = old.c_bp[src_l];
                ls.c_u[dst_l] = old.c_u[src_l];
                ls.env_w_g[dst_l] = old.env_w_g[src_l];
                ls.env_w_k[dst_l] = old.env_w_k[src_l];
                ls.p_w_g[dst_l] = old.p_w_g[src_l];
            }
            for l in 1..4 {
                let min_next = ls.log2_fc_hz[l - 1] + MIN_LANE_CUTOFF_GAP_OCT;
                if ls.log2_fc_hz[l] < min_next {
                    ls.log2_fc_hz[l] = min_next.min(MAX_LOG2_FC_HZ);
                }
            }
            // Pull backwards if upper lane clipped at MAX_LOG2_FC_HZ.
            for l in (0..3).rev() {
                let max_prev = ls.log2_fc_hz[l + 1] - MIN_LANE_CUTOFF_GAP_OCT;
                if ls.log2_fc_hz[l] > max_prev {
                    ls.log2_fc_hz[l] = max_prev.max(MIN_LOG2_FC_HZ);
                }
            }
        }
    }
}

fn pool_simo_bla_spectra(profiles: &[StemPhysicsProfile], sample_rate_hz: f64) -> ErbSpectrum2048 {
    let freqs = build_erb_frequency_grid(sample_rate_hz, NUM_ERB_VF_BINS);
    let mut h_l = vec![[0.0_f64; 2]; NUM_ERB_VF_BINS];
    let mut h_r = vec![[0.0_f64; 2]; NUM_ERB_VF_BINS];
    let mut w_sum = vec![0.0_f64; NUM_ERB_VF_BINS];
    let mut ir_l_best: Vec<f64> = Vec::new();
    let mut ir_r_best: Vec<f64> = Vec::new();
    let mut best_coh = -1.0_f64;

    for p in profiles {
        let stem_w = p.linear_coherence.max(0.05);
        if p.linear_coherence > best_coh && !p.bla_spec.ir_l.is_empty() {
            best_coh = p.linear_coherence;
            ir_l_best = p.bla_spec.ir_l.clone();
            ir_r_best = p.bla_spec.ir_r.clone();
        }
        let n = p.bla_spec.h_l.len().min(NUM_ERB_VF_BINS);
        for i in 0..n {
            let wi = stem_w * p.bla_spec.weights.get(i).copied().unwrap_or(1.0).max(0.0);
            h_l[i][0] += wi * p.bla_spec.h_l[i][0];
            h_l[i][1] += wi * p.bla_spec.h_l[i][1];
            h_r[i][0] += wi * p.bla_spec.h_r[i][0];
            h_r[i][1] += wi * p.bla_spec.h_r[i][1];
            w_sum[i] += wi;
        }
    }

    let mut weights = vec![1.0_f64; NUM_ERB_VF_BINS];
    for i in 0..NUM_ERB_VF_BINS {
        if w_sum[i] > 1.0e-12 {
            h_l[i][0] /= w_sum[i];
            h_l[i][1] /= w_sum[i];
            h_r[i][0] /= w_sum[i];
            h_r[i][1] /= w_sum[i];
            weights[i] = (w_sum[i] / (profiles.len().max(1) as f64)).clamp(0.1, 4.0);
        } else {
            h_l[i] = [1.0, 0.0];
            h_r[i] = [1.0, 0.0];
        }
    }
    ErbSpectrum2048 {
        sample_rate_hz,
        freqs_hz: freqs,
        h_l,
        h_r,
        weights,
        ir_l: ir_l_best,
        ir_r: ir_r_best,
    }
}

/// Builds the Stage 1 center-free SIMO Multi-Port Circuit-Union board `Theta_board` across all
/// enabled control stems (`ADR-0030`, `REQ-1.6`, `REQ-1.9`).
pub fn build_simo_circuit_union_board(
    base_seed: Option<&SonaV5ModelF64>,
    stems: &[AfarsControlStem<'_>],
    meta: &AfarsControlMeta,
    cfg: CircuitUnionBoardConfig,
) -> Result<CircuitUnionBoardResult, TrainError> {
    if stems.is_empty() {
        return Err(TrainError::InvalidControlSpec {
            context: "build_simo_circuit_union_board",
            detail: "at least one stem is required",
        });
    }
    let sr = cfg.sample_rate_hz.clamp(44_100.0, 192_000.0);
    let star_idx = stems
        .iter()
        .position(|s| s.is_reference_pivot && s.enabled)
        .or_else(|| stems.iter().position(|s| s.enabled))
        .unwrap_or(0);

    let stem_profiles: Vec<StemPhysicsProfile> = stems
        .iter()
        .map(|s| {
            analyze_stem_physics_profile_with_pdc(s, sr, cfg.is_stereo, cfg.target_pdc_samples)
        })
        .collect();

    let enabled_profiles: Vec<&StemPhysicsProfile> = stems
        .iter()
        .zip(&stem_profiles)
        .filter(|(s, _)| s.enabled)
        .map(|(_, p)| p)
        .collect();

    let max_nl = enabled_profiles
        .iter()
        .map(|p| p.nonlinear_ratio)
        .fold(0.0_f64, f64::max);
    let max_zoh = enabled_profiles
        .iter()
        .map(|p| p.zoh_staircase_score)
        .fold(0.0_f64, f64::max);
    let min_crest = enabled_profiles
        .iter()
        .map(|p| p.crest_ratio)
        .fold(1.0_f64, f64::min);
    let max_crest = enabled_profiles
        .iter()
        .map(|p| p.crest_ratio)
        .fold(1.0_f64, f64::max);
    let max_delay_snr = enabled_profiles
        .iter()
        .map(|p| p.delay_strength)
        .fold(0.0_f64, f64::max);
    let max_lfo_depth = enabled_profiles
        .iter()
        .map(|p| p.lfo_depth_score)
        .fold(0.0_f64, f64::max);
    let max_dry_r2 = enabled_profiles
        .iter()
        .filter(|p| p.rms_gain_db > -65.0)
        .map(|p| p.dry_corr_r2)
        .fold(0.0_f64, f64::max);
    let min_dry_r2 = enabled_profiles
        .iter()
        .filter(|p| p.rms_gain_db > -65.0)
        .map(|p| p.dry_corr_r2)
        .fold(1.0_f64, f64::min);

    let series_constraints =
        probe_series_board_constraints(stems, meta, sr, cfg.is_stereo, cfg.target_pdc_samples);
    // Wake S_c whenever incoherent harmonic/IMD energy exceeds -23 dB (`0.5%`, >10x above linear
    // leakage) OR a converged Stage-B seed already uses active nonlinear `S_c` stages.
    let seed_has_active_nl = base_seed.is_some_and(|m| {
        let st = &m.strips[0];
        let has_ro = st.w_ro_lr[0]
            .iter()
            .chain(&st.w_ro_lr[1])
            .any(|&w| w.abs() > 1.0e-4);
        has_ro
            && st
                .stages_s
                .iter()
                .any(|s| (0..4).any(|l| s.lin_mix[l] < 0.95 && s.drive[l] > 0.1))
    });
    let seed_has_active_p =
        base_seed.is_some_and(|m| m.pooled_p.phasor_freq_hz.iter().any(|&f| f.abs() > 1.0e-6));
    let has_active_nonlinear = max_nl > 0.005 || seed_has_active_nl;
    let has_active_dynamics = series_constraints.has_active_dynamics;
    let has_active_transport = max_delay_snr > 6.5 || series_constraints.has_active_transport;
    let has_active_quantizer = max_zoh > 0.08 || series_constraints.has_active_quantizer;
    let has_active_pooled_p = enabled_profiles.iter().any(|p| p.has_pooled_p) || seed_has_active_p;

    // Orthogonal G_di vs Strip 0 dry-correlation lock:
    // On P >= 1 multi-setting captures, lock g_di_lr = [0.0, 0.0] unless cross-setting observables
    // confirm an unclipped parallel dry blend bus (`R_dry^2 > 0.50` varying by `> 0.15` across stems
    // alongside nonlinear/ZOH wet processing).
    let needs_parallel_gdi = series_constraints.needs_parallel_gdi
        || (meta.num_controls >= 1
            && max_dry_r2 > PARALLEL_GDI_MIN_DRY_R2
            && (max_dry_r2 - min_dry_r2) > PARALLEL_GDI_MIN_DELTA_R2
            && (has_active_nonlinear || has_active_quantizer || has_active_transport));
    let _ = (min_crest, max_crest);

    let mut board = if let Some(seed) = base_seed {
        seed.clone()
    } else {
        let mut m = SonaV5ModelF64::new(sr);
        m.oversample_factor = cfg.oversample_factor;
        if cfg.is_stereo {
            m.header_flags |= DNBN_FLAG_STEREO_OUT;
        } else {
            m.header_flags &= !DNBN_FLAG_STEREO_OUT;
        }
        set_strip_unity_passthrough(&mut m.strips[0]);
        seed_strip_staggered_m_and_d(&mut m.strips[0]);
        let pooled_spec = pool_simo_bla_spectra(&stem_profiles, sr);
        let vf_cfg = ErbVectorFitConfig {
            num_modal_biquads: 8,
            max_t_reflections: 16,
            ..ErbVectorFitConfig::default()
        };
        if let Ok(vf) = fit_acoustic_erb_vector_fit(&pooled_spec, &vf_cfg) {
            project_coupled_modal_into_strip_l45(&mut m.strips[0], vf.g0_lr, &vf.modal_biquads);
            for (idx, tap) in vf.t_reflections.iter().take(16).enumerate() {
                m.t_reflections[idx] = *tap;
            }
        }
        m
    };

    board.controls = meta.descriptors.clone();

    // Wake S_c whenever off-center stems are nonlinear (preventing `0 * 2^delta == 0` dead-zone).
    // On a converged Stage-B `base_seed`, wake only pure-linear bypass lanes (`drive <= 1e-6 &&
    // lin_mix >= 0.999`) so `ReferencePivot` stays 0-ULP bit-identical for `ro_head_svd` and `L1`.
    if has_active_nonlinear {
        for c in 0..SONA_V5_CELLS_PER_STRIP {
            for l in 0..4 {
                if base_seed.is_some() {
                    if board.strips[0].stages_s[c].drive[l] <= 1.0e-6
                        && board.strips[0].stages_s[c].lin_mix[l] >= 0.999
                    {
                        board.strips[0].stages_s[c].drive[l] = BOARD_WAKE_MIN_S_DRIVE;
                    }
                } else if board.strips[0].stages_s[c].drive[l] < BOARD_WAKE_MIN_S_DRIVE {
                    board.strips[0].stages_s[c].drive[l] = BOARD_WAKE_MIN_S_DRIVE;
                }
            }
        }
    }

    // Wake D_c with strictly positive staggered ballistics so Log2TauAtk/Rel never divide by 0.
    if has_active_dynamics {
        for c in 0..SONA_V5_CELLS_PER_STRIP {
            let ds = &mut board.strips[0].stages_d[c];
            for l in 0..4 {
                if ds.tau_atk_inv_hz[l] <= 0.0 && ds.tau_rel_inv_hz[l] <= 0.0 {
                    if l < 2 {
                        ds.tau_atk_inv_hz[l] = STAGGERED_D_TAU_INV_HZ[l];
                    } else {
                        ds.tau_rel_inv_hz[l] = STAGGERED_D_TAU_INV_HZ[l];
                    }
                }
            }
        }
    }

    // Wake Op-T Quad 0 at pooled median active delay when any off-center stem exhibits transport delay.
    if has_active_transport && !is_op_t_quad_active(&board.transport_quads[0]) {
        let mut delays: Vec<f64> = enabled_profiles
            .iter()
            .filter(|p| p.delay_strength > 6.5 && p.peak_delay_48k >= 8.0)
            .map(|p| p.peak_delay_48k)
            .collect();
        delays.sort_by(f64::total_cmp);
        let med_d = delays
            .get(delays.len() / 2)
            .copied()
            .unwrap_or(1_200.0)
            .clamp(8.0, 96_000.0);
        let tq = &mut board.transport_quads[0];
        tq.delay_samples = [med_d, med_d * 1.007, med_d * 0.993, med_d * 1.013];
        tq.input_gains = [0.25; 4];
        tq.g_loop = 0.25;
        tq.damp_pole = 0.25;
        board.pooled_p.crossbar_op_gains[1] = board.pooled_p.crossbar_op_gains[1].max(0.5);
        for k in 0..4 {
            board.temporal_route.opt_to_lr[k] = [0.25, 0.25];
        }
    }

    // Wake Pooled Q pre/post routing if any stem shows ZOH/quantizer staircase artifacts.
    if has_active_quantizer && board.pooled_q.pre_mix <= 0.0 && board.pooled_q.post_mix <= 0.0 {
        board.pooled_q.post_mix = 1.0;
        board.pooled_q.beta_q = board.pooled_q.beta_q.max(4.0);
    }

    // Wake Pooled P carrier phasor if any stem shows LFO/pitch/phaser carrier modulation.
    if has_active_pooled_p
        && board
            .pooled_p
            .phasor_freq_hz
            .iter()
            .all(|&f| f.abs() <= 1.0e-6)
    {
        let med_hz = enabled_profiles
            .iter()
            .filter(|p| p.lfo_rate_hz > 0.05)
            .map(|p| p.lfo_rate_hz)
            .next()
            .unwrap_or(2.0)
            .clamp(0.1, 20.0);
        board.pooled_p.phasor_freq_hz[0] = med_hz;
        board.pooled_p.carrier_basis_w[0] = [0.5, 0.5, 0.5, 0.5];
    }

    // Apply orthogonal G_di dry-correlation lock only when cold-building a board from scratch;
    // when a converged Stage-B ReferencePivot seed is supplied, keep its `g_di_lr` intact so
    // `ro_head_svd` residuals match the exact ReferencePivot baseline (and `AFARS` modulates `GDi`).
    if base_seed.is_none() && meta.num_controls >= 1 && !needs_parallel_gdi {
        board.g_di_lr = [0.0, 0.0];
    }

    // Enforce strict intra-stage lane cutoff ordering on cold-built boards; preserve converged
    // Stage-B `base_seed` cutoffs untouched so `ro_head_svd` extracts residuals against the exact
    // 0-ULP ReferencePivot backbone.
    if base_seed.is_none() {
        enforce_strict_lane_cutoff_ordering(&mut board, cfg.tier);
    }
    board.clamp_stability_bounds();

    // Seed Strip 0 w_ro_head[0..8] via R_s^2-weighted off-center SVD + tap-mode-orthogonal basis.
    let lite_cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: cfg.oversample_factor,
        ..SonaV5EvalConfig::default()
    };
    let ro_head_report = if stems.len() > 1 {
        seed_strip0_w_ro_head_from_off_center_svd(
            &mut board,
            stems,
            star_idx,
            &lite_cfg,
            cfg.warmup_frames,
            cfg.is_stereo,
            cfg.ro_head_ridge_rel,
        )?
    } else {
        seed_strip_w_ro_head_orthogonal_fallback(&mut board.strips[0]);
        RoHeadSvdSeedReport::default()
    };
    // Keep `w_ro_head[0..8]` exclusively on Arena 0 (`Strip 0`) so broadcast `z_head[0..8]`
    // delivers exact `0-ULP` parity across `Lite ⊂ Full ⊂ Pro ⊂ Ultra` (`REQ-5.5`, `REQ-5.6`).
    for st in board.strips.iter_mut().skip(1) {
        st.w_ro_head = [[[0.0; 28]; 2]; 8];
    }

    let board_digest = compute_board_digest(&board, cfg.tier);
    let _ = max_lfo_depth;
    Ok(CircuitUnionBoardResult {
        board_model: board,
        board_digest,
        stem_profiles,
        star_idx,
        needs_parallel_gdi,
        has_active_nonlinear,
        has_active_dynamics,
        has_active_transport,
        has_active_quantizer,
        has_active_pooled_p,
        ro_head_report,
    })
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use super::*;

    #[test]
    fn test_circuit_union_board_wakes_off_center_drive_and_enforces_lane_ordering() {
        let sr = 48_000.0;
        let n = 4_096;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.35 * (TAU * 220.0 * t).sin() + 0.25 * (TAU * 587.0 * t).sin()
            })
            .collect();
        // Clean ReferencePivot (`Drive = 0`) vs strongly clipped off-center stem (`Drive = 10`).
        let wet_clean = dry.clone();
        let wet_clip: Vec<f64> = dry.iter().map(|&x| (6.0 * x).tanh()).collect();

        let stems = [
            AfarsControlStem {
                stem_index: 0,
                is_reference_pivot: true,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                dry_l: &dry,
                dry_r: &dry,
                target_l: &wet_clean,
                target_r: &wet_clean,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 1,
                is_reference_pivot: false,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: {
                    let mut u = [0.0; 16];
                    u[0] = 1.0;
                    u
                },
                dry_l: &dry,
                dry_r: &dry,
                target_l: &wet_clip,
                target_r: &wet_clip,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
        ];

        let meta = AfarsControlMeta {
            num_controls: 1,
            ..AfarsControlMeta::default()
        };
        let res = build_simo_circuit_union_board(
            None,
            &stems,
            &meta,
            CircuitUnionBoardConfig {
                is_stereo: false,
                ..CircuitUnionBoardConfig::default()
            },
        )
        .unwrap();

        assert!(
            res.has_active_nonlinear,
            "off-center distortion must wake S_c"
        );
        assert!(
            res.board_model.strips[0].stages_s[0].drive[0] >= BOARD_WAKE_MIN_S_DRIVE,
            "base S_c drive must be strictly positive for multiplicative Log2Drive reach"
        );
        // Verify strict intra-stage lane cutoff ordering on L_0..L_5.
        for st in 0..SONA_V5_STAGES_L {
            let fc = res.board_model.strips[0].stages_l[st].log2_fc_hz;
            for l in 1..4 {
                assert!(
                    fc[l] >= fc[l - 1] + MIN_LANE_CUTOFF_GAP_OCT - 1.0e-9,
                    "stage L_{st} lane ordering violated: {fc:?}"
                );
            }
        }
    }
}
