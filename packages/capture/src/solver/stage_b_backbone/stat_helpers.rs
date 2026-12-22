#![forbid(unsafe_code)]
//! Block-Triangular `STAT` (`256-D` `uplo='U'`, `< 0.2 ms`) helpers, stereo dry/wet buffer
//! marshalling, Constructive Strip Booster config selection, and visual milestone emission for
//! [`super`].

use std::collections::BTreeSet;

use dnam_engine::schema::DnamError;
use dnam_train::solver::vector_fit::{
    ErbSpectrum2048, NUM_ERB_VF_BINS, estimate_erb_bla_spectrum_with_framing, hz_to_erb,
};
use dnam_train::{
    BlaStimulusFraming, BlockTriangularStatPayload, CORE_PDC_LIVE_2X, ConstructiveBoosterConfig,
    SonaV5EvalConfig, SonaV5ModelF64, TrainRunner, contract_v5_stat_from_basis,
    decode_dnam_bin_to_v5_model, extract_v5_basis_matrix_1x, filter_basis_by_t_reflections,
    uplo_u_packed_len,
};
use dnam_vm::Tier;
use dnam_vm::bin::{ARENA_TIER_BYTES, DnamBinView};
use zerocopy::IntoBytes;
use zerocopy::byteorder::little_endian::F64;

use crate::proj::PROJ_STAT_BYTES_ULTRA;
use crate::proj::capsules::stat::pack_block_triangular_stat_uplo_u;
use crate::proj::capsules::verify_proj_stat_uplo_u;
use crate::proj::schema::DnamProjManifest;
use crate::solver::progress::telemetry::{
    VisualMilestoneMeta, VisualProbeAnchor, emit_sona_visual_milestone,
};
use crate::solver::progress::{TrainerProgressHandle, TrainingPhase};
use crate::solver::{SolverQualityMode, canonical_eval_warmup};
use crate::stimulus::fft::{Complex64, fft_radix2_in_place};
use crate::stimulus::pipeline::schoukens::{
    SCHOUKENS_R1_PERIOD_SAMPLES, build_odd_random_multisine_plan,
};

#[inline]
pub(crate) fn now_ms_token() -> Option<std::time::Instant> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        Some(std::time::Instant::now())
    }
    #[cfg(target_arch = "wasm32")]
    {
        None
    }
}

#[inline]
pub(crate) fn elapsed_ms_since(token: Option<std::time::Instant>) -> f32 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        token.map_or(0.0, |t| t.elapsed().as_secs_f32() * 1_000.0)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = token;
        0.0
    }
}

pub(crate) fn map_stage_err(err: impl core::fmt::Display) -> DnamError {
    DnamError::SchemaValidationError(format!("{err}"))
}

pub(crate) fn validate_ultra_dnam_bin(dnam_bin: &[u8]) -> Result<(), DnamError> {
    let view = DnamBinView::parse(dnam_bin).map_err(|_| DnamError::BufferTooSmall {
        expected: ARENA_TIER_BYTES[3],
        actual: dnam_bin.len(),
    })?;
    if view.retained_tier != Tier::Ultra {
        return Err(DnamError::BufferTooSmall {
            expected: ARENA_TIER_BYTES[3],
            actual: view.retained_tier.arena_bytes(),
        });
    }
    Ok(())
}

/// Live `2x` (`DECIM47_LIVE`) core oversampling PDC in `1x` host samples (`20` @ `48..192 kHz`).
pub(crate) const TRAIN_CORE_PDC_LIVE_2X: usize = CORE_PDC_LIVE_2X;

/// Builds explicit [`BlaStimulusFraming`] metadata when `manifest`'s `ReferencePivot` stem records a
/// canonical `16,384`-period `Schoukens–Pintelon` `Regime 1` odd-random multisine in
/// `coreset_regime_offsets` and `inpc_seed_256` is available (`None` for broadband/musical stems).
#[must_use]
pub(crate) fn build_bla_stimulus_framing_from_manifest(
    manifest: &DnamProjManifest,
    inpc_seed_256: Option<&[u8; 256]>,
    active_frames: usize,
) -> Option<BlaStimulusFraming> {
    let seed = inpc_seed_256?;
    let star = manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_reference_pivot)
        .or_else(|| manifest.stems_registry.iter().find(|s| s.enabled))?;
    let ep = star.extracted_physics.as_ref()?;
    let o = ep.coreset_regime_offsets;
    let r1_end = o[1] as usize;
    if o[0] != 0
        || r1_end < SCHOUKENS_R1_PERIOD_SAMPLES
        || r1_end > active_frames
        || !r1_end.is_multiple_of(SCHOUKENS_R1_PERIOD_SAMPLES)
    {
        return None;
    }
    let plan = build_odd_random_multisine_plan(seed, &BTreeSet::new());
    let excited_bins: Vec<usize> = plan.excited_odd_bins.iter().map(|&(k, _)| k).collect();
    let sample_range = if r1_end >= 2 * SCHOUKENS_R1_PERIOD_SAMPLES {
        Some((SCHOUKENS_R1_PERIOD_SAMPLES, r1_end))
    } else {
        Some((0, SCHOUKENS_R1_PERIOD_SAMPLES))
    };
    Some(BlaStimulusFraming {
        period_fft_len: Some(SCHOUKENS_R1_PERIOD_SAMPLES),
        sample_range,
        excited_bins: Some(excited_bins),
    })
}

fn recompute_erb_quadrature_weights(freqs_hz: &[f64], coh: &[f64]) -> Vec<f64> {
    let m = freqs_hz.len().min(coh.len());
    if m < 2 {
        return vec![1.0_f64; m];
    }
    let erbs: Vec<f64> = freqs_hz[..m].iter().map(|&f| hz_to_erb(f)).collect();
    let mut d_erb = vec![1.0_f64; m];
    d_erb[0] = (erbs[1] - erbs[0]).max(1.0e-6);
    d_erb[m - 1] = (erbs[m - 1] - erbs[m - 2]).max(1.0e-6);
    for i in 1..(m - 1) {
        d_erb[i] = (0.5 * (erbs[i + 1] - erbs[i - 1])).max(1.0e-6);
    }
    let mean_de = d_erb.iter().sum::<f64>() / (m as f64);
    let inv_mean = 1.0 / mean_de.max(1.0e-12);
    (0..m)
        .map(|i| (coh[i].clamp(1.0e-4, 1.0) * d_erb[i] * inv_mean).clamp(1.0e-4, 4.0))
        .collect()
}

fn compute_chirp_dft_spectra(
    dry_lr: &[[f32; 2]],
    wet_lr: &[[f32; 2]],
    mono_out: bool,
    dual_in: bool,
    r3_s: usize,
    mono_len: usize,
) -> (
    Vec<Complex64>,
    Vec<Complex64>,
    Vec<Complex64>,
    Vec<Complex64>,
) {
    let n_fft = SCHOUKENS_R1_PERIOD_SAMPLES;
    let taper_len = 32_usize.min(mono_len / 16).max(1);
    let taper_start = mono_len - taper_len;
    let (dl, dr, tl, tr) = build_stereo_buffers(
        &dry_lr[r3_s..],
        &wet_lr[r3_s..],
        mono_out,
        dual_in,
        mono_len,
    );
    let mut ul = vec![Complex64::default(); n_fft];
    let mut ur = vec![Complex64::default(); n_fft];
    let mut yl = vec![Complex64::default(); n_fft];
    let mut yr = vec![Complex64::default(); n_fft];
    for i in 0..mono_len {
        let w = if i >= taper_start {
            let rem = (mono_len - 1 - i) as f64 / (taper_len as f64);
            0.5 * (1.0 - (core::f64::consts::PI * rem).cos())
        } else {
            1.0
        };
        ul[i] = Complex64::new(dl[i] * w, 0.0);
        ur[i] = Complex64::new(dr[i] * w, 0.0);
        yl[i] = Complex64::new(tl[i] * w, 0.0);
        yr[i] = Complex64::new(tr[i] * w, 0.0);
    }
    fft_radix2_in_place(&mut ul, false);
    fft_radix2_in_place(&mut ur, false);
    fft_radix2_in_place(&mut yl, false);
    fft_radix2_in_place(&mut yr, false);
    (ul, ur, yl, yr)
}

/// Fills `Law 0.C` mains-hum exclusion notches (`> 4.5 * df` gaps in `Regime 1`) and the
/// `[20.0..20.6 kHz]` ultrasonic converter guard band using the zero-initial-state `Regime 3`
/// monophonic logarithmic chirp (`Law 0.E`) whenever boundary transfer agreement confirms
/// consistent single-port/diagonal linear transfer (`err_sq <= 0.15 * ref_sq`).
fn augment_bla_spec_with_regime3_chirp(
    spec: &mut ErbSpectrum2048,
    manifest: &DnamProjManifest,
    dry_lr: &[[f32; 2]],
    wet_lr: &[[f32; 2]],
    active_samples: usize,
) {
    let mono_out = manifest.base.io_config.output_mode == "mono";
    let dual_in = manifest.base.io_config.inputs >= 2;
    let Some(star) = manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_reference_pivot)
        .or_else(|| manifest.stems_registry.iter().find(|s| s.enabled))
    else {
        return;
    };
    let Some(ep) = star.extracted_physics.as_ref() else {
        return;
    };
    let o = ep.coreset_regime_offsets;
    let r3_s = o[2] as usize;
    let r3_e = (o[3] as usize)
        .min(active_samples)
        .min(dry_lr.len())
        .min(wet_lr.len());
    let r3_len = r3_e.saturating_sub(r3_s);
    if r3_len < 4_096 {
        return;
    }
    let n_fft = SCHOUKENS_R1_PERIOD_SAMPLES;
    let half = n_fft / 2;
    let mono_len = ((r3_len * 55) / 100).min(n_fft);
    if mono_len < 4_096 {
        return;
    }

    let (ul, ur, yl, yr) =
        compute_chirp_dft_spectra(dry_lr, wet_lr, mono_out, dual_in, r3_s, mono_len);
    let max_u_sq = (1..half)
        .map(|k| ul[k].norm_sqr().min(ur[k].norm_sqr()))
        .fold(0.0_f64, f64::max);
    if max_u_sq <= 1.0e-18 {
        return;
    }
    let min_u_sq = max_u_sq * 1.0e-4;
    let ridge = (max_u_sq * 1.0e-10).max(1.0e-18);
    let eval_bin = |k: usize| -> Option<([f64; 2], [f64; 2])> {
        let pl = ul[k].norm_sqr();
        let pr = ur[k].norm_sqr();
        if k == 0 || k >= half || pl < min_u_sq || pr < min_u_sq {
            return None;
        }
        let dl = pl + ridge;
        let dr = pr + ridge;
        let hl = [
            (yl[k].re * ul[k].re + yl[k].im * ul[k].im) / dl,
            (yl[k].im * ul[k].re - yl[k].re * ul[k].im) / dl,
        ];
        let hr = [
            (yr[k].re * ur[k].re + yr[k].im * ur[k].im) / dr,
            (yr[k].im * ur[k].re - yr[k].re * ur[k].im) / dr,
        ];
        Some((hl, hr))
    };

    let df = spec.sample_rate_hz / (n_fft as f64);
    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    let mut cmp_cnt = 0_usize;
    for (i, &f_hz) in spec.freqs_hz.iter().enumerate() {
        if !(75.0..=900.0).contains(&f_hz) {
            continue;
        }
        let k = (f_hz / df).round() as usize;
        if let Some((hl, hr)) = eval_bin(k) {
            let dl0 = hl[0] - spec.h_l[i][0];
            let dl1 = hl[1] - spec.h_l[i][1];
            let dr0 = hr[0] - spec.h_r[i][0];
            let dr1 = hr[1] - spec.h_r[i][1];
            err_sq += dl0 * dl0 + dl1 * dl1 + dr0 * dr0 + dr1 * dr1;
            ref_sq += spec.h_l[i][0] * spec.h_l[i][0]
                + spec.h_l[i][1] * spec.h_l[i][1]
                + spec.h_r[i][0] * spec.h_r[i][0]
                + spec.h_r[i][1] * spec.h_r[i][1];
            cmp_cnt += 1;
        }
    }
    if cmp_cnt < 8 || ref_sq <= 1.0e-18 || err_sq > 0.15 * ref_sq {
        return;
    }

    let mut entries: Vec<(f64, [f64; 2], [f64; 2], f64)> = (0..spec.freqs_hz.len())
        .map(|i| (spec.freqs_hz[i], spec.h_l[i], spec.h_r[i], 1.0_f64))
        .collect();
    let gap_min_hz = 4.5 * df;
    for w in spec.freqs_hz.windows(2) {
        if w[1] - w[0] <= gap_min_hz {
            continue;
        }
        let mut k_lo = ((w[0] / df).ceil() as usize) + 1;
        if k_lo.is_multiple_of(2) {
            k_lo += 1;
        }
        let k_hi = ((w[1] / df).floor() as usize).saturating_sub(1);
        let mut k = k_lo;
        while k <= k_hi {
            if let Some((hl, hr)) = eval_bin(k) {
                entries.push(((k as f64) * df, hl, hr, 0.95));
            }
            k += 2;
        }
    }
    let last_hz = spec.freqs_hz.last().copied().unwrap_or(0.0);
    let mut k_hf = (((last_hz / df).ceil() as usize) + 2) | 1;
    let k_hf_max = ((20_600.0 / df).floor() as usize).min(half.saturating_sub(2));
    while k_hf <= k_hf_max {
        if let Some((hl, hr)) = eval_bin(k_hf) {
            entries.push(((k_hf as f64) * df, hl, hr, 0.90));
        }
        k_hf += 6;
    }

    entries.sort_by(|a, b| a.0.total_cmp(&b.0));
    let coh: Vec<f64> = entries.iter().map(|e| e.3).collect();
    spec.freqs_hz = entries.iter().map(|e| e.0).collect();
    spec.h_l = entries.iter().map(|e| e.1).collect();
    spec.h_r = entries.iter().map(|e| e.2).collect();
    spec.weights = recompute_erb_quadrature_weights(&spec.freqs_hz, &coh);
}

/// Estimates the Pass-1 [`ErbSpectrum2048`] from `Regime 1` periodic multisine framing and fuses
/// `Regime 3` monophonic chirp bins (`Law 0.E`) across `Law 0.C` mains-hum exclusion notches and
/// the `[20.0..20.6 kHz]` ultrasonic transition band when coherent.
pub(super) fn build_precomputed_bla_spectrum(
    manifest: &DnamProjManifest,
    dry_lr: &[[f32; 2]],
    wet_lr: &[[f32; 2]],
    active_samples: usize,
    framing: &BlaStimulusFraming,
) -> Option<ErbSpectrum2048> {
    let mono_out = manifest.base.io_config.output_mode == "mono";
    let dual_in = manifest.base.io_config.inputs >= 2;
    let sr_hz = f64::from(manifest.base.sample_rate_train_hz.max(8_000));
    let bla_end = framing
        .sample_range
        .map_or(active_samples, |(_, e)| e.min(active_samples))
        .min(dry_lr.len())
        .min(wet_lr.len());
    if bla_end < 64 {
        return None;
    }
    let (bla_dl, bla_dr, bla_tl, bla_tr) =
        build_stereo_buffers(dry_lr, wet_lr, mono_out, dual_in, bla_end);
    let mut pre_spec = estimate_erb_bla_spectrum_with_framing(
        &bla_dl,
        &bla_dr,
        &bla_tl,
        &bla_tr,
        sr_hz,
        NUM_ERB_VF_BINS,
        Some(framing),
    )
    .ok()?;
    augment_bla_spec_with_regime3_chirp(&mut pre_spec, manifest, dry_lr, wet_lr, active_samples);
    Some(pre_spec)
}

/// Shifts a zero-latency aligned target waveform right by `pdc` samples so `target_pdc[n]`
/// aligns causally with `dnam-train`'s `oversample_factor = 2` (`DECIM47_LIVE`, `PDC = 20`) forward pass.
#[must_use]
pub(crate) fn shift_target_right_by_pdc(target: &[f64], pdc: usize) -> Vec<f64> {
    let n = target.len();
    if pdc == 0 || pdc >= n {
        return target.to_vec();
    }
    let mut shifted = vec![0.0_f64; n];
    shifted[pdc..n].copy_from_slice(&target[..n - pdc]);
    shifted
}

pub(crate) fn build_stereo_buffers(
    dry_lr: &[[f32; 2]],
    wet_lr: &[[f32; 2]],
    mono_out: bool,
    dual_in: bool,
    n: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let keep_in_r = dual_in || !mono_out;
    let in_l: Vec<f64> = dry_lr[..n].iter().map(|lr| f64::from(lr[0])).collect();
    let in_r: Vec<f64> = dry_lr[..n]
        .iter()
        .map(|lr| f64::from(if keep_in_r { lr[1] } else { lr[0] }))
        .collect();
    let tgt_l: Vec<f64> = wet_lr[..n].iter().map(|lr| f64::from(lr[0])).collect();
    let tgt_r: Vec<f64> = wet_lr[..n]
        .iter()
        .map(|lr| f64::from(if mono_out { lr[0] } else { lr[1] }))
        .collect();
    (in_l, in_r, tgt_l, tgt_r)
}

/// Serializes `(packed_gram_256, cross_256)` into the canonical `267,264 B` `uplo='U'` `STAT` chunk
/// (`PROJ_STAT_BYTES_ULTRA`, `ref[container.proj.stat-uplo-u]`).
#[must_use]
pub fn serialize_v3_stat_chunk_ultra(
    packed_gram_256: &[f64],
    cross_256: &[[f64; 2]; 256],
) -> Vec<u8> {
    let n_pack = uplo_u_packed_len(256);
    let mut words = Vec::<F64>::with_capacity(n_pack + 512);
    for idx in 0..n_pack {
        let v = packed_gram_256.get(idx).copied().unwrap_or(0.0);
        words.push(F64::new(if v.is_finite() { v } else { 0.0 }));
    }
    for &[cl, _] in cross_256 {
        words.push(F64::new(if cl.is_finite() { cl } else { 0.0 }));
    }
    for &[_, cr] in cross_256 {
        words.push(F64::new(if cr.is_finite() { cr } else { 0.0 }));
    }
    debug_assert_eq!(words.as_bytes().len(), PROJ_STAT_BYTES_ULTRA);
    words.as_bytes().to_vec()
}

/// Packed `Ultra` `STAT` serialization triple: `(stat_bytes, packed_gram_256, cross_256)`.
pub(crate) type UltraStatTriple = (Vec<u8>, Vec<f64>, [[f64; 2]; 256]);

/// Expands a [`BlockTriangularStatPayload`] (`dim <= 226`) into the `256`-column `(packed_gram_256,
/// cross_256)` representation alongside canonical `267,264 B` `STAT` bytes.
pub(crate) fn payload_to_ultra_stat_triple(
    payload: &BlockTriangularStatPayload,
) -> Result<UltraStatTriple, DnamError> {
    let stat_bytes = pack_block_triangular_stat_uplo_u(payload)?;
    let mut packed_gram_256 = vec![0.0_f64; uplo_u_packed_len(256)];
    let active_packed = uplo_u_packed_len(payload.dim);
    for idx in 0..active_packed {
        packed_gram_256[idx] = if payload.mono_shared_gram {
            payload.gram_l[idx]
        } else {
            0.5 * (payload.gram_l[idx] + payload.gram_r[idx])
        };
    }
    let mut cross_256 = [[0.0_f64; 2]; 256];
    for i in 0..payload.dim.min(256) {
        cross_256[i] = [payload.rhs_l[i], payload.rhs_r[i]];
    }
    Ok((stat_bytes, packed_gram_256, cross_256))
}

/// Contracts a `SONA v5.0` `.dnam-bin`'s frozen `Ultra` trajectory into the canonical `267,264 B`
/// Block-Triangular `uplo='U'` `STAT` chunk (`ref[container.proj.stat-uplo-u]`).
pub fn compute_v3_stat_chunk_bytes(
    dnam_bin: &[u8],
    mono_out: bool,
    dry_lr: &[[f32; 2]],
    wet_lr: &[[f32; 2]],
    active_samples: usize,
    _stride: usize,
) -> Result<Vec<u8>, DnamError> {
    validate_ultra_dnam_bin(dnam_bin)?;
    let n = active_samples.min(dry_lr.len()).min(wet_lr.len());
    let warmup = canonical_eval_warmup(n).min(n.saturating_sub(1));
    if n <= warmup + 1 {
        let stat_bytes = vec![0_u8; PROJ_STAT_BYTES_ULTRA];
        let _ = verify_proj_stat_uplo_u(&stat_bytes)?;
        return Ok(stat_bytes);
    }
    let model = decode_dnam_bin_to_v5_model(dnam_bin).map_err(map_stage_err)?;
    let (in_l, in_r, tgt_l_raw, tgt_r_raw) =
        build_stereo_buffers(dry_lr, wet_lr, mono_out, true, n);
    let os = model.oversample_factor.clamp(1, 2);
    let pdc = if os >= 2 { TRAIN_CORE_PDC_LIVE_2X } else { 0 };
    let tgt_l = shift_target_right_by_pdc(&tgt_l_raw, pdc);
    let tgt_r = shift_target_right_by_pdc(&tgt_r_raw, pdc);
    let eval_cfg = SonaV5EvalConfig {
        tier: Tier::Ultra,
        sample_rate_hz: model.sample_rate_hz,
        oversample_factor: os,
        ..SonaV5EvalConfig::default()
    };
    let phi = extract_v5_basis_matrix_1x(&model, &in_l, &in_r, &eval_cfg).map_err(map_stage_err)?;
    let psi = filter_basis_by_t_reflections(&phi, &model, &eval_cfg);
    let runner = TrainRunner::cpu();
    let payload = contract_v5_stat_from_basis(
        &psi,
        &tgt_l,
        &tgt_r,
        (warmup + pdc).min(n.saturating_sub(1)),
        Some(&runner),
    )
    .map_err(map_stage_err)?;
    pack_block_triangular_stat_uplo_u(&payload)
}

pub(crate) fn select_booster_config(
    quality_mode: SolverQualityMode,
    sr_hz: f64,
    warmup: usize,
    is_stereo: bool,
    mean_gamma_phase_sq: f64,
) -> ConstructiveBoosterConfig {
    let mut cfg = ConstructiveBoosterConfig {
        sample_rate_hz: sr_hz,
        oversample_factor: 2,
        warmup_frames: warmup,
        is_stereo,
        mean_gamma_phase_sq: mean_gamma_phase_sq.clamp(0.0, 1.0),
        ..ConstructiveBoosterConfig::default()
    };
    match quality_mode {
        SolverQualityMode::BestUntilDiminishingReturns => {
            cfg.lite_lbfgs_steps = 28;
            cfg.tier_lbfgs_steps = 16;
            cfg.ste_polish_steps = 4;
            cfg.candidates_per_tier = 4;
        }
        SolverQualityMode::ThresholdStop {
            max_polish_iters: 0,
            ..
        } => {
            cfg.lite_lbfgs_steps = 2;
            cfg.tier_lbfgs_steps = 1;
            cfg.ste_polish_steps = 1;
            cfg.candidates_per_tier = 1;
        }
        SolverQualityMode::ThresholdStop {
            max_polish_iters, ..
        } if max_polish_iters <= 1 => {
            cfg.lite_lbfgs_steps = 4;
            cfg.tier_lbfgs_steps = 2;
            cfg.ste_polish_steps = 1;
            cfg.candidates_per_tier = 2;
        }
        SolverQualityMode::ThresholdStop {
            max_polish_iters, ..
        } => {
            cfg.lite_lbfgs_steps = (max_polish_iters.saturating_mul(6)).clamp(6, 28);
            cfg.tier_lbfgs_steps = (max_polish_iters.saturating_mul(3)).clamp(4, 16);
            cfg.ste_polish_steps = 2;
            cfg.candidates_per_tier = 2;
        }
    }
    cfg
}

pub(crate) fn emit_stage_b_milestone(
    progress: &TrainerProgressHandle,
    model: &SonaV5ModelF64,
    dry_lr: &[[f32; 2]],
    anchor: &mut Option<VisualProbeAnchor>,
    permille: u16,
    step: u32,
) {
    let Some(ref mut anc) = *anchor else {
        return;
    };
    let n = anc.render_len.min(dry_lr.len());
    let dl: Vec<f32> = dry_lr[..n].iter().map(|lr| lr[0]).collect();
    let dr: Vec<f32> = dry_lr[..n].iter().map(|lr| lr[1]).collect();
    emit_sona_visual_milestone(
        progress,
        model,
        &dl,
        &dr,
        anc,
        VisualMilestoneMeta {
            phase: TrainingPhase::StageBBackbone,
            permille,
            step,
            total_steps: 4,
            stage_step: step,
            stage_total_steps: 4,
            tier: Tier::Ultra,
            best_loss: f32::NAN,
            dyn_env_db: f32::NAN,
            tier_phase_lock_db: [f32::NAN; 4],
            tier_ltas_db: [f32::NAN; 4],
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use dnam_train::encode_v5_model_to_dnam_bin;
    use dnam_vm::bin::strip_dnam_bin_to_tier;

    #[test]
    fn test_stat_helpers_validation_pdc_serialization_and_booster_modes() {
        let mut model = SonaV5ModelF64::new(48_000.0);
        model.g_di_lr = [0.8, 0.8];
        let ultra_bin = encode_v5_model_to_dnam_bin(&model, Tier::Ultra).unwrap();
        validate_ultra_dnam_bin(&ultra_bin).unwrap();
        assert!(validate_ultra_dnam_bin(&ultra_bin[..32]).is_err());
        let lite_bin = strip_dnam_bin_to_tier(&ultra_bin, Tier::Lite).unwrap();
        assert!(validate_ultra_dnam_bin(lite_bin).is_err());

        // PDC target shift edge cases.
        let sig = vec![1.0, 2.0, 3.0, 4.0];
        assert_eq!(shift_target_right_by_pdc(&sig, 0), sig);
        assert_eq!(shift_target_right_by_pdc(&sig, 8), sig);
        assert_eq!(shift_target_right_by_pdc(&sig, 2), vec![0.0, 0.0, 1.0, 2.0]);

        // Ultra STAT serialization sanitizes non-finite inputs and preserves exact wire size.
        let mut gram = vec![0.0_f64; uplo_u_packed_len(256)];
        gram[0] = f64::NAN;
        gram[1] = 1.5;
        let mut cross = [[0.0_f64; 2]; 256];
        cross[0] = [f64::INFINITY, f64::NEG_INFINITY];
        cross[1] = [0.25, -0.5];
        let packed = serialize_v3_stat_chunk_ultra(&gram, &cross);
        assert_eq!(packed.len(), PROJ_STAT_BYTES_ULTRA);

        // Short and active compute_v3_stat_chunk_bytes paths (both stereo & mono).
        let short_lr = vec![[0.1_f32; 2]; 8];
        let short_stat =
            compute_v3_stat_chunk_bytes(&ultra_bin, true, &short_lr, &short_lr, 8, 1).unwrap();
        assert_eq!(short_stat.len(), PROJ_STAT_BYTES_ULTRA);

        let dry_lr: Vec<[f32; 2]> = (0..512)
            .map(|i| {
                let s = 0.25 * ((i as f32) * 0.13).sin();
                [s, 0.8 * s]
            })
            .collect();
        let active_stat =
            compute_v3_stat_chunk_bytes(&ultra_bin, false, &dry_lr, &dry_lr, 512, 1).unwrap();
        assert_eq!(active_stat.len(), PROJ_STAT_BYTES_ULTRA);
        let active_mono_stat =
            compute_v3_stat_chunk_bytes(&ultra_bin, true, &dry_lr, &dry_lr, 512, 1).unwrap();
        assert_eq!(active_mono_stat.len(), PROJ_STAT_BYTES_ULTRA);

        // All three quality mode branches of select_booster_config.
        let c_best = select_booster_config(
            SolverQualityMode::BestUntilDiminishingReturns,
            48_000.0,
            64,
            true,
            0.9,
        );
        assert_eq!(c_best.lite_lbfgs_steps, 28);
        assert_eq!(c_best.candidates_per_tier, 4);
        let c_fast = select_booster_config(
            SolverQualityMode::ThresholdStop {
                target_slack_milli_db: 0,
                max_polish_iters: 1,
            },
            48_000.0,
            64,
            false,
            0.9,
        );
        assert_eq!(c_fast.lite_lbfgs_steps, 4);
        assert_eq!(c_fast.tier_lbfgs_steps, 2);
        assert_eq!(c_fast.ste_polish_steps, 1);
        let c_mid = select_booster_config(
            SolverQualityMode::ThresholdStop {
                target_slack_milli_db: 0,
                max_polish_iters: 3,
            },
            48_000.0,
            64,
            true,
            0.5,
        );
        assert_eq!(c_mid.lite_lbfgs_steps, 18);
        assert_eq!(c_mid.tier_lbfgs_steps, 9);

        // Visual milestone emission: None no-op and Some active anchor.
        let slot = std::sync::Arc::new(crate::solver::AtomicTrainerProgress::new());
        let handle = TrainerProgressHandle::from_slot(std::sync::Arc::clone(&slot));
        let mut no_anchor = None;
        emit_stage_b_milestone(&handle, &model, &dry_lr, &mut no_anchor, 100, 1);
        let dl: Vec<f32> = dry_lr.iter().map(|lr| lr[0]).collect();
        let mut anchor = VisualProbeAnchor::from_stereo_probe(&dl, 64, 48_000.0);
        emit_stage_b_milestone(&handle, &model, &dry_lr, &mut anchor, 500, 2);
        assert_eq!(slot.poll().progress_permille, 500);

        // Explicit BLA stimulus framing extraction from canonical Schoukens coreset offsets.
        let mut manifest = DnamProjManifest::default_reference();
        let seed = [0x42_u8; 256];
        assert!(
            build_bla_stimulus_framing_from_manifest(&manifest, Some(&seed), 120_000).is_none()
        );
        manifest
            .stems_registry
            .push(crate::proj::schema::StemRegistryEntry {
                stem_id: "reference_pivot".into(),
                chunk_id: 0,
                enabled: true,
                is_reference_pivot: true,
                controls_meta: Default::default(),
                provenance: crate::proj::schema::StemProvenance {
                    input_pcm_sha256: "0".repeat(64),
                    target_pcm_sha256: "0".repeat(64),
                    num_frames: 120_000,
                },
                user_metadata: Default::default(),
                extracted_physics: Some(crate::proj::schema::ExtractedPhysics {
                    coreset_regime_offsets: [0, 32_768, 73_568, 99_968, 120_000],
                    ..Default::default()
                }),
            });
        assert!(build_bla_stimulus_framing_from_manifest(&manifest, None, 120_000).is_none());
        let f25 = build_bla_stimulus_framing_from_manifest(&manifest, Some(&seed), 120_000)
            .expect("2.5s framing");
        assert_eq!(f25.period_fft_len, Some(SCHOUKENS_R1_PERIOD_SAMPLES));
        assert_eq!(f25.sample_range, Some((16_384, 32_768)));
        assert!(f25.excited_bins.as_ref().is_some_and(|b| b.len() > 2_000));
        manifest.stems_registry[0]
            .extracted_physics
            .as_mut()
            .unwrap()
            .coreset_regime_offsets = [0, 16_384, 52_384, 76_384, 96_000];
        let f20 = build_bla_stimulus_framing_from_manifest(&manifest, Some(&seed), 96_000)
            .expect("2.0s framing");
        assert_eq!(f20.sample_range, Some((0, 16_384)));
    }
}
