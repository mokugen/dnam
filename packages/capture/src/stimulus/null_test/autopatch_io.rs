#![forbid(unsafe_code)]
//! Audio rendering, multi-regime alignment, `INPC`/`STMC`/`STAT` container updates, and
//! mode-matched LUFS tier-trim calibration helpers for [`super::run_live_null_test_and_autopatch`]
//! (`stimulus::null_test::autopatch_io`).

use dnam_engine::schema::DnamError;
use dnam_engine::{DnamEngine, Tier};
use dnam_train::{
    BlockTriangularStatPayload, SonaV5EvalConfig, SonaV5ModelF64, StatStemSufficientStats,
    contract_v5_stat_from_basis, encode_v5_model_to_dnam_bin, extract_v5_basis_matrix_1x,
    filter_basis_by_t_reflections, merge_stat_stems_and_solve, unpack_readout_weights_into_model,
};
use dnam_vm::SonaVm;
use dnam_vm::bin::{DnamBinView, strip_dnam_bin_to_tier};
use dnam_vm::math::DefaultMathBackend;
use zerocopy::byteorder::little_endian::F64;
use zerocopy::{FromBytes, IntoBytes};

use crate::align::{estimate_multiregime_alignment, realign_fractional_kaiser64};
use crate::proj::bundle::{
    DnamProjView, ProjChunkInput, build_dnam_proj_container_with_dnam_bin, compact_to_capsules,
    export_runtime_dnam, verify_dnam_bin_zero_dc,
};
use crate::proj::directory::{ProjChunkKind, verify_proj_inpc_capsule, verify_proj_stmc_capsule};
use crate::proj::schema::DnamProjManifest;
use crate::proj::{PROJ_STAT_BYTES_ULTRA, STMC_FLAG_STEREO};
use crate::resampler::{
    resample_48k_to_arbitrary_rate, resample_arbitrary_rate_to_48k, resampled_frame_len,
};
use crate::solver::stage_a_probe::encode_v5_with_preserved_controls;
use crate::solver::{
    canonical_eval_warmup, certification_offline_bounce_for_tier, compute_integrated_lufs,
    compute_v3_stat_chunk_bytes, decode_coreset_lr,
};
use crate::targets::{DistillationTarget, StemStimulus};

pub(super) type StereoCorePair = (Vec<[f32; 2]>, Vec<[f32; 2]>);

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
    token.map_or(0.0, |t| t.elapsed().as_secs_f32() * 1_000.0)
}

#[inline]
pub(super) fn map_train_err(err: dnam_train::TrainError) -> DnamError {
    DnamError::SchemaValidationError(format!("{err}"))
}

/// Steps `engine` across `dry_l` / optional `dry_r` at `48 kHz`, compensating causal latency.
pub(super) fn render_engine_48k(
    engine: &mut DnamEngine<'_, DefaultMathBackend>,
    dry_l: &[f32],
    dry_r: Option<&[f32]>,
) -> (Vec<f32>, Vec<f32>) {
    let n_frames = dry_l.len();
    let lat = engine.latency_samples();
    let mut out_l = Vec::with_capacity(n_frames);
    let mut out_r = Vec::with_capacity(n_frames);
    for n in 0..(n_frames + lat) {
        let il = if n < n_frames { dry_l[n] } else { 0.0 };
        let ir = if n < n_frames {
            dry_r.map_or(il, |r| r[n])
        } else {
            0.0
        };
        let [ml, mr] = engine.step_frame_sona(il, ir, false);
        if n >= lat {
            out_l.push(ml);
            out_r.push(mr);
        }
    }
    (out_l, out_r)
}

pub(super) struct AlignedLiveBuffers {
    pub(super) m_init_l: Vec<f32>,
    pub(super) m_init_r: Vec<f32>,
    pub(super) y_hw_l: Vec<f32>,
    pub(super) y_hw_r: Option<Vec<f32>>,
}

/// Renders hardware target at `target_sr`, resamples to `48 kHz`, renders initial engine output,
/// and aligns hardware return against `m_init_l` (or `dry_l_48k` if model output is silent).
pub(super) fn render_hardware_and_align(
    target: &mut dyn DistillationTarget,
    engine: &mut DnamEngine<'_, DefaultMathBackend>,
    raw_dev_sr: u32,
    star_ctrls: &[f32],
    dry_l_48k: &[f32],
    dry_r_48k: Option<&[f32]>,
) -> Result<AlignedLiveBuffers, DnamError> {
    let target_sr = if (8_000..=384_000).contains(&raw_dev_sr) {
        raw_dev_sr
    } else {
        48_000
    };
    let (stim_l, stim_r) = if target_sr == 48_000 {
        (dry_l_48k.to_vec(), dry_r_48k.map(<[f32]>::to_vec))
    } else {
        let dst_len = resampled_frame_len(48_000, 48_000, target_sr);
        (
            resample_48k_to_arbitrary_rate(dry_l_48k, target_sr, Some(dst_len)),
            dry_r_48k.map(|r| resample_48k_to_arbitrary_rate(r, target_sr, Some(dst_len))),
        )
    };

    target.reset_state();
    let hw_resp = target.render_stem(&StemStimulus {
        stem_id: "live_null_test_1s".to_string(),
        sample_rate_hz: target_sr,
        in_1: stim_l,
        in_2: stim_r,
        in_3: None,
        in_4: None,
        control_values: star_ctrls.to_vec(),
        control_trajectories: None,
        freeze_transition_window: None,
    })?;

    let resp_sr = hw_resp.sample_rate_hz.clamp(8_000, 384_000);
    let raw_wet_l_48k = if resp_sr == 48_000 {
        hw_resp.out_1.clone()
    } else {
        resample_arbitrary_rate_to_48k(&hw_resp.out_1, resp_sr, Some(48_000))
    };
    let raw_wet_r_48k = hw_resp.out_2.as_ref().map(|r| {
        if resp_sr == 48_000 {
            r.clone()
        } else {
            resample_arbitrary_rate_to_48k(r, resp_sr, Some(48_000))
        }
    });

    let (m_init_l, m_init_r) = render_engine_48k(engine, dry_l_48k, dry_r_48k);
    let model_e: f64 = m_init_l.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let align_ref = if model_e > 1.0e-12 {
        m_init_l.as_slice()
    } else {
        dry_l_48k
    };
    let cmp_len = align_ref.len().min(raw_wet_l_48k.len());
    let (lag, inv) = if cmp_len >= 64 {
        match estimate_multiregime_alignment(
            &align_ref[..cmp_len],
            &raw_wet_l_48k[..cmp_len],
            48_000,
            512,
        ) {
            Ok(al) => (al.total_lag_samples, al.polarity_inverted),
            Err(_) => (0.0, false),
        }
    } else {
        (0.0, false)
    };
    let y_hw_l = realign_fractional_kaiser64(&raw_wet_l_48k, lag, 0.0, inv);
    let y_hw_r = raw_wet_r_48k
        .as_ref()
        .map(|r| realign_fractional_kaiser64(r, lag, 0.0, inv));

    Ok(AlignedLiveBuffers {
        m_init_l,
        m_init_r,
        y_hw_l,
        y_hw_r,
    })
}

/// Extracts `(dry_coreset_lr, wet_coreset_lr)` for the enabled `ReferencePivot` stem if present.
pub(super) fn extract_star_coreset_pair(
    view: &DnamProjView<'_>,
    manifest: &DnamProjManifest,
) -> Option<StereoCorePair> {
    let inpc_raw = view.chunk_slice(ProjChunkKind::Inpc, 0)?;
    let inpc_view = verify_proj_inpc_capsule(inpc_raw).ok()?;
    let star_entry = manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_reference_pivot)?;
    let stmc_raw = view.chunk_slice(ProjChunkKind::Stmc, star_entry.chunk_id)?;
    let stmc_view = verify_proj_stmc_capsule(stmc_raw).ok()?;
    let dry_core_lr = decode_coreset_lr(
        inpc_view.dry_coreset_fp32,
        usize::from(inpc_view.channels).max(1),
    );
    let stmc_ch = if (stmc_view.flags & STMC_FLAG_STEREO) != 0 {
        2
    } else {
        1
    };
    let star_wet_lr = decode_coreset_lr(stmc_view.wet_coreset_fp32, stmc_ch);
    Some((dry_core_lr, star_wet_lr))
}

pub(super) fn build_live_dry_wet_pairs(
    dry_l_48k: &[f32],
    dry_r_48k: Option<&[f32]>,
    y_hw_l: &[f32],
    y_hw_r: Option<&[f32]>,
    verify_n: usize,
    mono_out: bool,
) -> StereoCorePair {
    let live_dry: Vec<[f32; 2]> = (0..verify_n)
        .map(|i| {
            [
                dry_l_48k[i],
                if mono_out {
                    dry_l_48k[i]
                } else {
                    dry_r_48k.map_or(dry_l_48k[i], |r| r[i])
                },
            ]
        })
        .collect();
    let live_wet: Vec<[f32; 2]> = (0..verify_n)
        .map(|i| {
            let tl = y_hw_l.get(i).copied().unwrap_or(0.0);
            let tr = if mono_out {
                tl
            } else {
                y_hw_r.and_then(|r| r.get(i).copied()).unwrap_or(tl)
            };
            [tl, tr]
        })
        .collect();
    (live_dry, live_wet)
}

fn to_f64_channels(frames: &[[f32; 2]]) -> (Vec<f64>, Vec<f64>) {
    let mut l = Vec::with_capacity(frames.len());
    let mut r = Vec::with_capacity(frames.len());
    for &[vl, vr] in frames {
        l.push(f64::from(vl));
        r.push(f64::from(vr));
    }
    (l, r)
}

fn contract_stem_stat(
    model: &SonaV5ModelF64,
    dry: &[[f32; 2]],
    wet: &[[f32; 2]],
    warmup: usize,
) -> Result<BlockTriangularStatPayload, DnamError> {
    let (dry_l, dry_r) = to_f64_channels(dry);
    let (wet_l_raw, wet_r_raw) = to_f64_channels(wet);
    let os = model.oversample_factor.clamp(1, 2);
    let pdc = if os >= 2 {
        crate::solver::stage_b_backbone::V5_TRAIN_PDC_2X
    } else {
        0
    };
    let wet_l = crate::solver::stage_b_backbone::shift_v5_target_by_pdc(&wet_l_raw, pdc);
    let wet_r = crate::solver::stage_b_backbone::shift_v5_target_by_pdc(&wet_r_raw, pdc);
    let eval_cfg = SonaV5EvalConfig {
        tier: Tier::Ultra,
        oversample_factor: os,
        ..SonaV5EvalConfig::default()
    };
    let basis =
        extract_v5_basis_matrix_1x(model, &dry_l, &dry_r, &eval_cfg).map_err(map_train_err)?;
    let filt = filter_basis_by_t_reflections(&basis, model, &eval_cfg);
    contract_v5_stat_from_basis(
        &filt,
        &wet_l,
        &wet_r,
        (warmup + pdc).min(dry_l.len().saturating_sub(1)),
        None,
    )
    .map_err(map_train_err)
}

pub(super) struct CholeskyPatchSpec<'a> {
    pub(super) init_dbin: &'a [u8],
    pub(super) star_core_pair: Option<&'a StereoCorePair>,
    pub(super) live_dry: &'a [[f32; 2]],
    pub(super) live_wet: &'a [[f32; 2]],
    pub(super) rig_drifted_pre: bool,
    pub(super) mono_out: bool,
    pub(super) need_stereo_in: bool,
    pub(super) tail_time_ms: f32,
}

/// Applies Block-Triangular `STAT` weighted readout patching and mode-matched LUFS tier-trim
/// calibration on a SONA v5.0 model (`ref[container.proj.stat-uplo-u]`).
pub(super) fn apply_cholesky_patch_and_calibrate_trims(
    model: &mut SonaV5ModelF64,
    spec: &CholeskyPatchSpec<'_>,
) -> Result<Vec<u8>, DnamError> {
    let saved_trims = model.tier_gain_trim;
    model.tail_time_ms = f64::from(spec.tail_time_ms);

    let mut stat_stems: Vec<StatStemSufficientStats> = Vec::with_capacity(2);
    if let Some((d_star, w_star)) = spec.star_core_pair {
        let sn = d_star.len().min(w_star.len()).min(8_192);
        if sn > 64 {
            let p_star = contract_stem_stat(model, &d_star[..sn], &w_star[..sn], 64)?;
            stat_stems.push(StatStemSufficientStats {
                payload: p_star,
                weight: 1.0_f64,
                enabled: true,
            });
        }
    }
    let live_weight = if spec.rig_drifted_pre {
        2.5_f64
    } else {
        0.25_f64
    };
    let p_live = contract_stem_stat(model, spec.live_dry, spec.live_wet, 64)?;
    stat_stems.push(StatStemSufficientStats {
        payload: p_live,
        weight: live_weight,
        enabled: true,
    });

    let (_merged, w_l, w_r) =
        merge_stat_stems_and_solve(&stat_stems, 1.0e-6).map_err(map_train_err)?;
    unpack_readout_weights_into_model(model, Tier::Ultra, &w_l, &w_r, 0);

    if let Some((d_star, w_star)) = spec.star_core_pair
        && d_star.len().min(w_star.len()) > 128
    {
        let sn = d_star.len().min(w_star.len());
        let warmup_cal = canonical_eval_warmup(sn);
        let keep_in_r = spec.need_stereo_in || !spec.mono_out;
        let cal_in_l: Vec<f32> = d_star[..sn].iter().map(|lr| lr[0]).collect();
        let cal_in_r: Vec<f32> = d_star[..sn]
            .iter()
            .map(|lr| if keep_in_r { lr[1] } else { lr[0] })
            .collect();
        model.tier_gain_trim = [1.0; 4];
        let raw_dbin = encode_v5_model_to_dnam_bin(model, Tier::Ultra).map_err(map_train_err)?;
        let raw_view = DnamBinView::parse(&raw_dbin)
            .map_err(|e| DnamError::SchemaValidationError(format!("{e}")))?;
        let max_t = raw_view.retained_tier;
        let mut lufs = [-120.0_f64; 4];
        for (t_idx, tier) in [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra]
            .into_iter()
            .enumerate()
        {
            let eff_tier = if tier.index() <= max_t.index() {
                tier
            } else {
                max_t
            };
            let tier_slice = strip_dnam_bin_to_tier(&raw_dbin, eff_tier)
                .map_err(|e| DnamError::SchemaValidationError(format!("{e}")))?;
            let tier_view = DnamBinView::parse(tier_slice)
                .map_err(|e| DnamError::SchemaValidationError(format!("{e}")))?;
            let offline_bounce = certification_offline_bounce_for_tier(tier);
            let mut vm = SonaVm::<DefaultMathBackend>::from_view_owned(
                &tier_view,
                eff_tier,
                48_000.0,
                offline_bounce,
            )
            .map_err(|e| DnamError::SchemaValidationError(format!("{e}")))?;
            let lat = vm.get_latency_samples();
            let mut pad_in_l = cal_in_l.clone();
            pad_in_l.resize(sn + lat, 0.0);
            let mut pad_in_r = cal_in_r.clone();
            pad_in_r.resize(sn + lat, 0.0);
            let (mut ol, mut or) = (vec![0.0_f32; sn + lat], vec![0.0_f32; sn + lat]);
            vm.process_block(&pad_in_l, &pad_in_r, &mut ol, &mut or)
                .map_err(|e| DnamError::SchemaValidationError(format!("{e}")))?;
            let post: Vec<[f32; 2]> = ol[warmup_cal + lat..sn + lat]
                .iter()
                .zip(&or[warmup_cal + lat..sn + lat])
                .map(|(&l, &r)| [l, if spec.mono_out { l } else { r }])
                .collect();
            lufs[t_idx] = compute_integrated_lufs(&post, 48_000);
        }
        if lufs[3] > -100.0 {
            for t in 0..3 {
                if lufs[t] > -100.0 {
                    let delta_lu = (lufs[3] - lufs[t]).clamp(-12.0, 12.0);
                    model.tier_gain_trim[t] = 10.0_f64.powf(delta_lu / 20.0).clamp(0.0625, 16.0);
                }
            }
        }
    } else {
        for (t, &trim) in saved_trims.iter().enumerate() {
            model.tier_gain_trim[t] = if trim.is_finite() && (0.0625..=16.0).contains(&trim) {
                trim
            } else {
                1.0
            };
        }
    }

    let patched_dbin = encode_v5_with_preserved_controls(
        model,
        spec.init_dbin,
        spec.mono_out,
        spec.need_stereo_in,
    )?;
    verify_dnam_bin_zero_dc(&patched_dbin)?;
    Ok(patched_dbin)
}

pub(super) struct StatRebuildSpec<'a> {
    pub(super) patched_dbin: &'a [u8],
    pub(super) star_core_pair: Option<&'a StereoCorePair>,
    pub(super) live_dry: &'a [[f32; 2]],
    pub(super) live_wet: &'a [[f32; 2]],
    pub(super) verify_n: usize,
    pub(super) mono_out: bool,
    pub(super) compacted: bool,
}

/// Accumulates live `STAT` chunk (`G_0 + 0.25 * dG`), rebuilds `.dnam-proj`, and exports `.dnam`.
pub(super) fn update_stat_and_rebuild_proj(
    view: &DnamProjView<'_>,
    updated_manifest: &mut DnamProjManifest,
    spec: &StatRebuildSpec<'_>,
) -> Result<(Vec<u8>, Vec<u8>), DnamError> {
    let gamma_stat = 0.25_f64;
    let delta_stat_res = compute_v3_stat_chunk_bytes(
        spec.patched_dbin,
        spec.mono_out,
        spec.live_dry,
        spec.live_wet,
        spec.verify_n,
        4,
    );
    let patched_stat_bytes = match (view.chunk_slice(ProjChunkKind::Stat, 0), delta_stat_res) {
        (Some(prev_stat), Ok(sb_bytes))
            if prev_stat.len() == PROJ_STAT_BYTES_ULTRA
                && sb_bytes.len() == PROJ_STAT_BYTES_ULTRA =>
        {
            let prev_words = <[F64]>::ref_from_bytes(prev_stat)
                .map_err(|_| DnamError::SchemaValidationError("invalid STAT f64".to_string()))?;
            let delta_words = <[F64]>::ref_from_bytes(&sb_bytes).map_err(|_| {
                DnamError::SchemaValidationError("invalid delta STAT f64".to_string())
            })?;
            let sum_words: Vec<F64> = prev_words
                .iter()
                .zip(delta_words.iter())
                .map(|(pv, dv)| {
                    let sum = pv.get() + gamma_stat * dv.get();
                    F64::new(if sum.is_finite() { sum } else { 0.0 })
                })
                .collect();
            sum_words.as_bytes().to_vec()
        }
        (_, Ok(sb_bytes)) => sb_bytes,
        _ => spec
            .star_core_pair
            .and_then(|(d, w)| {
                compute_v3_stat_chunk_bytes(
                    spec.patched_dbin,
                    spec.mono_out,
                    d,
                    w,
                    d.len().min(w.len()),
                    4,
                )
                .ok()
            })
            .unwrap_or_else(|| vec![0u8; PROJ_STAT_BYTES_ULTRA]),
    };

    let mut new_chunks = Vec::new();
    for (entry, &slice) in view.directory.iter().zip(&view.chunk_slices) {
        let kind = entry.kind()?;
        match kind {
            ProjChunkKind::Stat => new_chunks.push(ProjChunkInput {
                kind: ProjChunkKind::Stat,
                chunk_id: 0,
                payload: patched_stat_bytes.clone(),
            }),
            ProjChunkKind::Wght | ProjChunkKind::Auth => {}
            other => new_chunks.push(ProjChunkInput {
                kind: other,
                chunk_id: entry.chunk_id,
                payload: slice.to_vec(),
            }),
        }
    }

    let raw_patched_proj =
        build_dnam_proj_container_with_dnam_bin(updated_manifest, &new_chunks, spec.patched_dbin)?;
    let patched_proj = if spec.compacted {
        compact_to_capsules(&raw_patched_proj)?
    } else {
        raw_patched_proj
    };
    let patched_dnam = export_runtime_dnam(&patched_proj, None)?;
    Ok((patched_proj, patched_dnam))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cholesky_patch_and_calibrate_trims_with_and_without_star_pair() {
        let mut model = SonaV5ModelF64::new(48_000.0);
        model.g_di_lr = [0.6, 0.6];
        let init_dbin = encode_v5_model_to_dnam_bin(&model, Tier::Ultra).unwrap();

        let n = 512_usize;
        let dry: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let s = 0.25 * ((i as f32) * 0.11).sin() + 0.15 * ((i as f32) * 0.37).sin();
                [s, 0.9 * s]
            })
            .collect();
        let wet: Vec<[f32; 2]> = dry.iter().map(|&[l, r]| [0.8 * l, 0.8 * r]).collect();

        // 1. Without star_core_pair: preserves valid trims and sanitizes non-finite/out-of-range trims.
        let mut m_no_star = model.clone();
        m_no_star.tier_gain_trim = [1.5, f64::NAN, 100.0, 1.0];
        let patched_no_star = apply_cholesky_patch_and_calibrate_trims(
            &mut m_no_star,
            &CholeskyPatchSpec {
                init_dbin: &init_dbin,
                star_core_pair: None,
                live_dry: &dry,
                live_wet: &wet,
                rig_drifted_pre: false,
                mono_out: true,
                need_stereo_in: false,
                tail_time_ms: 25.0,
            },
        )
        .unwrap();
        assert!(!patched_no_star.is_empty());
        assert_eq!(m_no_star.tier_gain_trim, [1.5, 1.0, 1.0, 1.0]);

        // 2. With star_core_pair + rig_drifted_pre + stereo: runs full 4-tier mode-matched LUFS calibration.
        let pair = (dry.clone(), wet.clone());
        let mut m_star = model.clone();
        m_star.oversample_factor = 1;
        let patched_star = apply_cholesky_patch_and_calibrate_trims(
            &mut m_star,
            &CholeskyPatchSpec {
                init_dbin: &init_dbin,
                star_core_pair: Some(&pair),
                live_dry: &dry,
                live_wet: &wet,
                rig_drifted_pre: true,
                mono_out: false,
                need_stereo_in: true,
                tail_time_ms: 40.0,
            },
        )
        .unwrap();
        assert!(!patched_star.is_empty());
        assert!(
            m_star
                .tier_gain_trim
                .iter()
                .all(|v| v.is_finite() && *v > 0.0)
        );
    }
}
