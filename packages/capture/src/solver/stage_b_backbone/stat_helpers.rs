#![forbid(unsafe_code)]
//! `256-D` `uplo='U'` `STAT` chunk helpers, stereo dry/wet buffer marshalling, Pass-2 config
//! selection, and visual milestone emission for [`super`].

use dnam_engine::schema::DnamError;
use dnam_train::solver::StereoTrainingPairs;
use dnam_train::solver::pass2_opt::Pass2OptConfig;
use dnam_train::{
    TrainRunner, decode_dnam_bin_to_model, extract_stat_256d_gram, uplo_u_packed_len,
};
use dnam_vm::Tier;
use dnam_vm::bin::{ARENA_TIER_BYTES, DnamBinView};
use zerocopy::IntoBytes;
use zerocopy::byteorder::little_endian::F64;

use crate::proj::PROJ_STAT_BYTES_ULTRA;
use crate::proj::capsules::verify_proj_stat_uplo_u;
use crate::solver::progress::telemetry::{
    VisualMilestoneMeta, VisualProbeAnchor, emit_sona_visual_milestone,
};
use crate::solver::progress::{TrainerProgressHandle, TrainingPhase};
use crate::solver::{SolverQualityMode, canonical_eval_warmup};

#[inline]
pub(super) fn now_ms_token() -> Option<std::time::Instant> {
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
pub(super) fn elapsed_ms_since(token: Option<std::time::Instant>) -> f32 {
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

pub(super) fn map_stage_err(err: impl core::fmt::Display) -> DnamError {
    DnamError::SchemaValidationError(format!("{err}"))
}

pub(super) fn validate_ultra_dnam_bin(dnam_bin: &[u8]) -> Result<(), DnamError> {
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

pub(super) fn build_stereo_buffers(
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
    for &[cl, cr] in cross_256 {
        words.push(F64::new(if cl.is_finite() { cl } else { 0.0 }));
        words.push(F64::new(if cr.is_finite() { cr } else { 0.0 }));
    }
    debug_assert_eq!(words.as_bytes().len(), PROJ_STAT_BYTES_ULTRA);
    words.as_bytes().to_vec()
}

/// Serializes `dnam_bin`'s `Ultra` trajectory Gram statistics (`267,264 B` `uplo='U'` `STAT`) directly.
pub fn compute_v3_stat_chunk_bytes(
    dnam_bin: &[u8],
    mono_out: bool,
    dry_lr: &[[f32; 2]],
    wet_lr: &[[f32; 2]],
    active_samples: usize,
    stride: usize,
) -> Result<Vec<u8>, DnamError> {
    validate_ultra_dnam_bin(dnam_bin)?;
    let n = active_samples.min(dry_lr.len()).min(wet_lr.len());
    let warmup = canonical_eval_warmup(n).min(n.saturating_sub(1));
    let (packed_gram_256, cross_256) = if n > warmup + 1 {
        let model = decode_dnam_bin_to_model(dnam_bin).map_err(map_stage_err)?;
        let (in_l, in_r, tgt_l, tgt_r) = build_stereo_buffers(dry_lr, wet_lr, mono_out, true, n);
        extract_stat_256d_gram(
            &TrainRunner::cpu(),
            &model,
            &StereoTrainingPairs {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &tgt_l,
                target_r: &tgt_r,
            },
            warmup,
            stride.max(1),
        )
        .map_err(map_stage_err)?
    } else {
        (vec![0.0; uplo_u_packed_len(256)], [[0.0; 2]; 256])
    };
    let stat_bytes = serialize_v3_stat_chunk_ultra(&packed_gram_256, &cross_256);
    let _ = verify_proj_stat_uplo_u(&stat_bytes)?;
    Ok(stat_bytes)
}

pub(super) fn select_pass2_config(
    quality_mode: SolverQualityMode,
    sr_hz: f64,
    warmup: usize,
    single_input: bool,
    is_stereo: bool,
) -> Pass2OptConfig {
    let mut cfg = match quality_mode {
        SolverQualityMode::BestUntilDiminishingReturns => {
            Pass2OptConfig::desktop_full(sr_hz, warmup)
        }
        SolverQualityMode::ThresholdStop {
            max_polish_iters, ..
        } if max_polish_iters <= 1 => Pass2OptConfig {
            num_prescreen_seeds: 2,
            top_k_seeds: 1,
            max_epochs: 1,
            adamw_steps: 1,
            ssbroyden_block_iters: 1,
            diminishing_patience: 1,
            qat_polish_steps: 0,
            use_progressive_matryoshka: false,
            use_pcgrad: false,
            fast_threshold_stop: true,
            ..Pass2OptConfig::browser_webgpu(sr_hz, warmup)
        },
        SolverQualityMode::ThresholdStop {
            max_polish_iters, ..
        } => Pass2OptConfig {
            num_prescreen_seeds: (max_polish_iters * 4).clamp(16, 64),
            top_k_seeds: max_polish_iters.clamp(2, 4),
            max_epochs: max_polish_iters.clamp(2, 16),
            adamw_steps: (max_polish_iters * 2).clamp(4, 24),
            ssbroyden_block_iters: max_polish_iters.clamp(2, 12),
            diminishing_patience: 2,
            qat_polish_steps: (max_polish_iters / 2).clamp(1, 4),
            ..Pass2OptConfig::browser_webgpu(sr_hz, warmup)
        },
    };
    cfg.single_input = single_input;
    cfg.is_stereo = is_stereo;
    cfg
}

pub(super) fn emit_stage_b_milestone(
    progress: &TrainerProgressHandle,
    model: &dnam_train::SonaModelF64,
    dry_lr: &[[f32; 2]],
    anchor: &mut Option<VisualProbeAnchor>,
    permille: u16,
    step: u32,
) {
    if let Some(a) = anchor.as_mut() {
        let m = a.render_len.min(dry_lr.len());
        let in_l: Vec<f32> = dry_lr[..m].iter().map(|lr| lr[0]).collect();
        let in_r: Vec<f32> = dry_lr[..m].iter().map(|lr| lr[1]).collect();
        emit_sona_visual_milestone(
            progress,
            model,
            &in_l,
            &in_r,
            a,
            VisualMilestoneMeta {
                phase: TrainingPhase::StageBBackbone,
                permille,
                step,
                total_steps: 2,
                stage_step: step,
                stage_total_steps: 2,
                tier: Tier::Ultra,
                best_loss: f32::NAN,
                dyn_env_db: f32::NAN,
                tier_phase_lock_db: [f32::NAN; 4],
                tier_ltas_db: [f32::NAN; 4],
            },
        );
    }
}
