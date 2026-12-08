//! Phase 2A generic Sobol/log-spaced prescreening and Top-K diverse basin selection
//! (`ref[train.pipeline.backbone-trajectory-opt]`, `REQ-1.9`).

mod seeds;

use crate::error::TrainError;
use crate::gpu::abi::{PrescreenUniforms, TILE_FRAMES};
use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossConfig, UattLossWeights};
use crate::perceptual::uatt::RepeatabilityBaseline;
use crate::runner::{PrescreenInput, TrainRunner};

use super::super::model::{SonaModelF64, StereoTrainingPairs};
use super::Pass2OptConfig;
use super::eval::eval_model_pass2_audio_pred_only;
use super::theta::TIER_QUADS;
use super::varpro_sync::{VarProSyncCtx, materialize_tier_view, refresh_tier_readouts_varpro};

pub use seeds::generate_generic_sobol_seeds;
pub(super) use seeds::{
    build_clean_broadband_polyadaa_candidate, generate_generic_sobol_seeds_with_offset,
    init_universal_multiscale_core_quads, seed_feature_vec, seed_pass1_inert_defaults,
    unpack_prescreen_seed,
};

#[inline]
pub(super) fn tier_index_for_quads(q_count: usize) -> usize {
    match q_count {
        0..=4 => 0,
        5..=6 => 1,
        7..=8 => 2,
        _ => 3,
    }
}

/// Ranked Phase-2A initial candidate basin returned by [`prescreen_top_k_diverse`].
#[derive(Clone, Debug)]
pub(super) struct PrescreenCandidate {
    pub model: SonaModelF64,
    pub seed_index: usize,
    pub loss: f64,
}

/// Selects a deterministic, dry-input representative sub-window start index `[0..n - win_len]`
/// balancing dry active energy and Zone `2+3` transient crest density so prescreening and fast
/// windows remain invariant to wet target compression, limiting, or gain scaling.
#[must_use]
pub(super) fn pick_representative_window_start(
    in_l: &[f64],
    in_r: &[f64],
    win_len: usize,
) -> usize {
    let n = in_l.len().min(in_r.len());
    if win_len == 0 || win_len >= n {
        return 0;
    }
    let slack = n - win_len;
    let mut best_start = 0_usize;
    let mut best_score = -1.0_f64;
    let num_steps = 8_usize.min(slack + 1).max(2);
    for k in 0..num_steps {
        let start = (k * slack) / (num_steps - 1);
        let end = start + win_len;
        let mut energy = 0.0_f64;
        let mut peak_sq = 0.0_f64;
        for (&l, &r) in in_l[start..end].iter().zip(&in_r[start..end]) {
            let p = 0.5 * (l * l + r * r);
            energy += p;
            if p > peak_sq {
                peak_sq = p;
            }
        }
        let mean_sq = energy / (win_len as f64);
        let score = mean_sq + 0.15 * peak_sq;
        if score.is_finite() && score > best_score {
            best_score = score;
            best_start = start;
        }
    }
    best_start
}

/// Evaluates `config.num_prescreen_seeds` Sobol seeds via `runner.prescreen_population`, retains up
/// to `top_k` diverse basins (alongside any Pass-1 modal baseline), scores each with fast prefix
/// VarPro projection under `homotopy_at(0.0)`, and returns candidates sorted best-first.
#[cfg(test)]
pub(super) fn prescreen_top_k_diverse(
    runner: &TrainRunner,
    base_model: &SonaModelF64,
    pairs: StereoTrainingPairs<'_>,
    config: Pass2OptConfig,
    top_k: usize,
    noise_pair: Option<(&[f64], &[f64])>,
) -> Result<Vec<PrescreenCandidate>, TrainError> {
    prescreen_top_k_diverse_with_options(runner, base_model, pairs, config, top_k, noise_pair, None)
}

pub(super) fn prescreen_top_k_diverse_with_options(
    runner: &TrainRunner,
    base_model: &SonaModelF64,
    pairs: StereoTrainingPairs<'_>,
    config: Pass2OptConfig,
    top_k: usize,
    noise_pair: Option<(&[f64], &[f64])>,
    repeatability: Option<&RepeatabilityBaseline>,
) -> Result<Vec<PrescreenCandidate>, TrainError> {
    let n = pairs.aligned_len();
    let n_seeds = config.num_prescreen_seeds.clamp(1, 128);
    let k_keep = top_k.clamp(1, 8).min(n_seeds);
    let seed_table = generate_generic_sobol_seeds_with_offset(
        n_seeds,
        config.sample_rate_hz,
        config.prescreen_seed_offset,
    );
    let in_pairs: Vec<[f32; 2]> = (0..n)
        .map(|t| [pairs.in_l[t] as f32, pairs.in_r[t] as f32])
        .collect();
    let tgt_pairs: Vec<[f32; 2]> = (0..n)
        .map(|t| [pairs.target_l[t] as f32, pairs.target_r[t] as f32])
        .collect();
    let scores = runner.prescreen_population(&PrescreenInput {
        uniforms: PrescreenUniforms {
            num_seeds: n_seeds as u32,
            num_frames: n as u32,
            num_quads: 1,
            num_stems: 1,
            sample_rate_hz: config.sample_rate_hz as f32,
            eps_floor: 1.0e-5,
            _pad0: 0,
            _pad1: 0,
        },
        input_audio: &in_pairs,
        target_audio: &tgt_pairs,
        seed_params: &seed_table,
    })?;

    let num_tiles = n.div_ceil(TILE_FRAMES).max(1);
    let mut ranked: Vec<(usize, f64)> = (0..n_seeds)
        .map(|s| {
            let mut sum = 0.0_f64;
            let mut cnt = 0_usize;
            for tile in 0..num_tiles {
                if let Some(&val) = scores.get(s * num_tiles + tile)
                    && val.is_finite()
                {
                    sum += f64::from(val);
                    cnt += 1;
                }
            }
            let avg = if cnt > 0 {
                sum / (cnt as f64)
            } else {
                f64::INFINITY
            };
            (s, avg)
        })
        .collect();
    ranked.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    let mut chosen_seeds = Vec::with_capacity(k_keep);
    chosen_seeds.push(ranked[0].0);
    let pool_cap = (k_keep * 6).clamp(16.min(n_seeds), n_seeds);
    let best_raw = ranked[0].1.max(1.0e-6);
    while chosen_seeds.len() < k_keep {
        let mut best_pick = None;
        let mut best_obj = f64::INFINITY;
        for &(s_idx, raw_score) in ranked.iter().take(pool_cap) {
            if chosen_seeds.contains(&s_idx) {
                continue;
            }
            let f_cand = seed_feature_vec(&seed_table, s_idx);
            let min_dist = chosen_seeds
                .iter()
                .map(|&sel| {
                    let f_sel = seed_feature_vec(&seed_table, sel);
                    f_cand
                        .iter()
                        .zip(&f_sel)
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum::<f64>()
                        .sqrt()
                })
                .fold(f64::INFINITY, f64::min);
            let rel_raw = if raw_score.is_finite() {
                raw_score / best_raw
            } else {
                1.0e6
            };
            let obj = rel_raw - 0.15 * min_dist;
            if obj < best_obj {
                best_obj = obj;
                best_pick = Some(s_idx);
            }
        }
        if let Some(pick) = best_pick {
            chosen_seeds.push(pick);
        } else {
            break;
        }
    }

    let eval_ti = if config.use_progressive_matryoshka && config.active_quads > 4 {
        0
    } else {
        tier_index_for_quads(config.active_quads.clamp(1, 10))
    };
    let target_ti = tier_index_for_quads(config.active_quads.clamp(1, 10));
    let sync_top = eval_ti == target_ti;
    let q_count = TIER_QUADS[eval_ti];
    let m = if config.use_progressive_matryoshka && config.active_quads > 4 {
        n.min(2_048)
    } else {
        n.min(4_096)
    };
    let win_start = pick_representative_window_start(&pairs.in_l[..n], &pairs.in_r[..n], m);
    let win_end = win_start + m;
    let prefix_warmup = config.warmup_frames.min(m / 4);
    let prefix_pairs = StereoTrainingPairs {
        in_l: &pairs.in_l[win_start..win_end],
        in_r: &pairs.in_r[win_start..win_end],
        target_l: &pairs.target_l[win_start..win_end],
        target_r: &pairs.target_r[win_start..win_end],
    };
    let noise_win = noise_pair.map(|(nl, nr)| (&nl[win_start..win_end], &nr[win_start..win_end]));
    let prefix_loss = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
        prefix_pairs,
        noise_win,
        repeatability,
        UattLossConfig {
            sample_rate_hz: config.sample_rate_hz,
            warmup: prefix_warmup,
            single_input: config.single_input,
            is_stereo: config.is_stereo,
            ..UattLossConfig::default()
        },
    )?;
    let w0 = UattLossWeights::homotopy_at(0.0);
    let has_pass1_modal = base_model.active_fir_taps > 0 || base_model.active_kautz_pairs > 0;
    let w_ro0_was_zero =
        base_model.w_ro[0][6].abs() < 1.0e-9 && base_model.w_ro[0][7].abs() < 1.0e-9;

    let ctx = VarProSyncCtx {
        runner,
        pairs: prefix_pairs,
        loss_eval: &prefix_loss,
        weights: w0,
        warmup: prefix_warmup,
    };

    let eval_seed = |seed_index: usize| -> Result<PrescreenCandidate, TrainError> {
        let mut cand = base_model.clone();
        unpack_prescreen_seed(&mut cand, &seed_table, seed_index, config.sample_rate_hz);
        let synced = refresh_tier_readouts_varpro(&ctx, &mut cand, eval_ti, sync_top)?;
        if !synced && w_ro0_was_zero {
            let init_w = if has_pass1_modal { 0.02 } else { 0.25 };
            cand.w_ro[0][6] = init_w;
            cand.w_ro[0][7] = init_w;
        }
        let view = materialize_tier_view(&cand, eval_ti);
        let (pred_l, pred_r) = eval_model_pass2_audio_pred_only(
            runner,
            &view,
            prefix_pairs.in_l,
            prefix_pairs.in_r,
            q_count,
        )?;
        let loss = prefix_loss
            .eval_and_adjoint(&pred_l, &pred_r, &w0, None, None)?
            .total;
        Ok(PrescreenCandidate {
            model: cand,
            seed_index,
            loss: if loss.is_finite() {
                loss
            } else {
                f64::INFINITY
            },
        })
    };

    let mut out = Vec::with_capacity(chosen_seeds.len() + 1);
    #[cfg(not(target_arch = "wasm32"))]
    {
        let workers = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .min(chosen_seeds.len());
        let allow_par = workers > 1
            && crate::cpu::core_and_adjoint::inner_quad_threads_allowed()
            && matches!(
                runner.active_backend(),
                crate::runner::ActiveComputeBackend::CpuSimd { .. }
            );
        if allow_par {
            type SlotItem = Option<Result<PrescreenCandidate, TrainError>>;
            let mut slot_results: Vec<SlotItem> = (0..chosen_seeds.len()).map(|_| None).collect();
            let chunk_size = chosen_seeds.len().div_ceil(workers);
            std::thread::scope(|s| {
                let mut chunks: Vec<(usize, &mut [SlotItem])> = slot_results
                    .chunks_mut(chunk_size)
                    .enumerate()
                    .map(|(ci, sl)| (ci * chunk_size, sl))
                    .collect();
                let mut it = chunks.drain(..);
                if let Some((base0, sl0)) = it.next() {
                    for (base_idx, sl) in it {
                        let seeds_slice = &chosen_seeds[base_idx..base_idx + sl.len()];
                        s.spawn(move || {
                            let _guard = crate::cpu::core_and_adjoint::enter_parallel_tier();
                            for (&seed_idx, dst) in seeds_slice.iter().zip(sl.iter_mut()) {
                                *dst = Some(eval_seed(seed_idx));
                            }
                        });
                    }
                    let _guard = crate::cpu::core_and_adjoint::enter_parallel_tier();
                    let seeds_slice = &chosen_seeds[base0..base0 + sl0.len()];
                    for (&seed_idx, dst) in seeds_slice.iter().zip(sl0.iter_mut()) {
                        *dst = Some(eval_seed(seed_idx));
                    }
                }
            });
            for slot in slot_results {
                out.push(slot.expect("prescreen worker slot")?);
            }
        } else {
            for &seed_index in &chosen_seeds {
                out.push(eval_seed(seed_index)?);
            }
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        for &seed_index in &chosen_seeds {
            out.push(eval_seed(seed_index)?);
        }
    }

    let best_sobol = if has_pass1_modal {
        out.iter().min_by(|a, b| a.loss.total_cmp(&b.loss)).cloned()
    } else {
        None
    };

    if has_pass1_modal {
        let seeded_base = seed_pass1_inert_defaults(
            base_model,
            Some(&seed_table),
            ranked[0].0,
            (n_seeds, config.prescreen_seed_offset, config.sample_rate_hz),
        );
        let mut baseline = seeded_base.clone();
        let view = materialize_tier_view(&baseline, eval_ti);
        let (pred_l, pred_r) = eval_model_pass2_audio_pred_only(
            runner,
            &view,
            prefix_pairs.in_l,
            prefix_pairs.in_r,
            q_count,
        )?;
        let loss = prefix_loss
            .eval_and_adjoint(&pred_l, &pred_r, &w0, None, None)?
            .total;
        if loss.is_finite() {
            let _ = refresh_tier_readouts_varpro(&ctx, &mut baseline, eval_ti, sync_top)?;
            let b_view = materialize_tier_view(&baseline, eval_ti);
            let (b_pred_l, b_pred_r) = eval_model_pass2_audio_pred_only(
                runner,
                &b_view,
                prefix_pairs.in_l,
                prefix_pairs.in_r,
                q_count,
            )?;
            let b_loss = prefix_loss
                .eval_and_adjoint(&b_pred_l, &b_pred_r, &w0, None, None)?
                .total;
            let (keep_model, keep_loss) = if b_loss.is_finite() && b_loss < loss {
                (baseline, b_loss)
            } else {
                (seeded_base, loss)
            };
            out.push(PrescreenCandidate {
                model: keep_model,
                seed_index: ranked[0].0,
                loss: keep_loss,
            });
        }
    }

    let best_so_far = out.iter().map(|c| c.loss).fold(f64::INFINITY, f64::min);
    let mut op_n_probes: Vec<(f64, f64, f64, f64)> = Vec::new();
    if best_so_far > 1.0e-4 || base_model.op_n_pre_zoh_hold_depth > 1.0e-6 {
        for z in [0.50_f64, 0.75, 0.875, 0.9375] {
            op_n_probes.push((z, 0.85, 0.0, 0.0));
            op_n_probes.push((z, 0.85, 0.75, 4.0));
        }
        op_n_probes.push((0.0, 0.0, 0.75, 4.0));
        if base_model.op_n_pre_zoh_hold_depth > 1.0e-6 && base_model.op_n_pre_beta_q <= 1.0e-6 {
            op_n_probes.push((base_model.op_n_pre_zoh_hold_depth, 0.85, 0.75, 4.0));
            op_n_probes.push((base_model.op_n_pre_zoh_hold_depth, 0.85, 0.75, 6.0));
        }
    }
    if !op_n_probes.is_empty() {
        let proto = if has_pass1_modal {
            seed_pass1_inert_defaults(
                base_model,
                Some(&seed_table),
                ranked[0].0,
                (n_seeds, config.prescreen_seed_offset, config.sample_rate_hz),
            )
        } else {
            build_clean_broadband_polyadaa_candidate(base_model, config.sample_rate_hz)
        };
        for &(zoh, kappa, gamma, beta) in &op_n_probes {
            let mut cand = proto.clone();
            cand.op_n_pre_zoh_hold_depth = zoh;
            cand.op_n_pre_kappa_h = kappa;
            cand.op_n_pre_gamma_bc = gamma;
            cand.op_n_pre_beta_q = beta;
            let _ = refresh_tier_readouts_varpro(&ctx, &mut cand, eval_ti, sync_top)?;
            let c_view = materialize_tier_view(&cand, eval_ti);
            let (p_l, p_r) = eval_model_pass2_audio_pred_only(
                runner,
                &c_view,
                prefix_pairs.in_l,
                prefix_pairs.in_r,
                q_count,
            )?;
            let c_loss = prefix_loss
                .eval_and_adjoint(&p_l, &p_r, &w0, None, None)?
                .total;
            if c_loss.is_finite() {
                out.push(PrescreenCandidate {
                    model: cand,
                    seed_index: ranked[0].0,
                    loss: c_loss,
                });
            }
        }
    }

    out.sort_by(|a, b| a.loss.total_cmp(&b.loss));
    if has_pass1_modal && k_keep == 1 {
        if let Some(sobol) = best_sobol {
            let top_is_sobol = out.first().is_some_and(|top| {
                top.seed_index == sobol.seed_index
                    && top
                        .model
                        .w_ro
                        .iter()
                        .zip(&sobol.model.w_ro)
                        .all(|(a, b)| a == b)
            });
            out.truncate(1);
            if !top_is_sobol {
                out.push(sobol);
            }
        } else {
            out.truncate(k_keep);
        }
    } else {
        out.truncate(k_keep);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_prescreen_top_k_diverse_selection_and_pass1_baseline_preservation() {
        let runner = TrainRunner::cpu();
        let n = 512_usize;
        let in_l: Vec<f64> = (0..n).map(|t| 0.35 * ((t as f64) * 0.05).sin()).collect();
        let in_r: Vec<f64> = (0..n).map(|t| 0.30 * ((t as f64) * 0.07).cos()).collect();
        let tgt_l: Vec<f64> = in_l.iter().map(|&v| 0.65 * v + 0.15 * v * v * v).collect();
        let tgt_r: Vec<f64> = in_r.iter().map(|&v| 0.55 * v - 0.12 * v * v * v).collect();

        let base = SonaModelF64::new(48_000.0);
        let cfg = Pass2OptConfig {
            num_prescreen_seeds: 32,
            warmup_frames: 32,
            active_quads: 4,
            ..Pass2OptConfig::default()
        };
        let cands = prescreen_top_k_diverse(
            &runner,
            &base,
            StereoTrainingPairs {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &tgt_l,
                target_r: &tgt_r,
            },
            cfg,
            4,
            None,
        )
        .unwrap();
        assert_eq!(cands.len(), 4);
        let mut distinct = cands.iter().map(|c| c.seed_index).collect::<Vec<_>>();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(distinct.len(), 4, "top-k candidates must be distinct seeds");
        assert!(cands.windows(2).all(|w| w[0].loss <= w[1].loss + 1.0e-12));

        // Exact Pass-1 FIR model must win/retain low loss cleanly (taper end to avoid OS pad step).
        let mut fir_in_l = in_l.clone();
        let mut fir_in_r = in_r.clone();
        for k in 0..16 {
            let w = 0.5 * (1.0 + (core::f64::consts::PI * ((k + 1) as f64) / 16.0).cos());
            fir_in_l[n - 16 + k] *= w;
            fir_in_r[n - 16 + k] *= w;
        }
        let mut fir_model = SonaModelF64::new(48_000.0);
        fir_model.direct_s2_u_gain = [0.0; 2];
        fir_model.active_fir_taps = 2;
        fir_model.fir_l[..2].copy_from_slice(&[0.6, -0.25]);
        fir_model.fir_r[..2].copy_from_slice(&[0.5, 0.2]);
        fir_model.pre_conv_u_gain = [1.0, 1.0];
        let mut fir_tgt_l = vec![0.0_f64; n];
        let mut fir_tgt_r = vec![0.0_f64; n];
        for t in 0..n {
            let xl_p = if t > 0 { fir_in_l[t - 1] } else { 0.0 };
            let xr_p = if t > 0 { fir_in_r[t - 1] } else { 0.0 };
            fir_tgt_l[t] = 0.6 * fir_in_l[t] - 0.25 * xl_p;
            fir_tgt_r[t] = 0.5 * fir_in_r[t] + 0.2 * xr_p;
        }
        let fir_cands = prescreen_top_k_diverse(
            &runner,
            &fir_model,
            StereoTrainingPairs {
                in_l: &fir_in_l,
                in_r: &fir_in_r,
                target_l: &fir_tgt_l,
                target_r: &fir_tgt_r,
            },
            cfg,
            4,
            None,
        )
        .unwrap();
        assert!(fir_cands[0].loss < 0.05, "loss={}", fir_cands[0].loss);
        assert!(
            fir_cands[0]
                .model
                .core_quads
                .iter()
                .any(|q| q.adaa_drive.iter().any(|&d| d.abs() > 0.1)),
            "Pass-1 baseline must retain active non-zero CoreQuad drives"
        );

        let quiet_then_loud: Vec<f64> = (0..1_024)
            .map(|t| if (512..768).contains(&t) { 1.0 } else { 0.0 })
            .collect();
        let rep_start = pick_representative_window_start(&quiet_then_loud, &quiet_then_loud, 256);
        assert_ne!(rep_start, 0);
        assert_eq!(
            pick_representative_window_start(&quiet_then_loud, &quiet_then_loud, 1_024),
            0
        );
        assert_eq!(tier_index_for_quads(1), 0);
        assert_eq!(tier_index_for_quads(4), 0);
        assert_eq!(tier_index_for_quads(5), 1);
        assert_eq!(tier_index_for_quads(8), 2);
        assert_eq!(tier_index_for_quads(10), 3);

        // Matryoshka (`eval_ti = 0 != target_ti`), `k_keep = 1` with `has_pass1_modal = true`, and `noise_pair`.
        let noise = vec![1.0e-5_f64; n];
        let mut matry_cfg = Pass2OptConfig {
            num_prescreen_seeds: 4,
            warmup_frames: 32,
            active_quads: 10,
            use_progressive_matryoshka: true,
            ..Pass2OptConfig::default()
        };
        let single_keep = prescreen_top_k_diverse_with_options(
            &runner,
            &fir_model,
            StereoTrainingPairs {
                in_l: &fir_in_l,
                in_r: &fir_in_r,
                target_l: &fir_tgt_l,
                target_r: &fir_tgt_r,
            },
            matry_cfg,
            1,
            Some((&noise, &noise)),
            None,
        )
        .unwrap();
        assert!(!single_keep.is_empty() && single_keep.len() <= 2);

        matry_cfg.active_quads = 4;
        matry_cfg.use_progressive_matryoshka = false;
        let single_no_modal = prescreen_top_k_diverse_with_options(
            &runner,
            &base,
            StereoTrainingPairs {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &tgt_l,
                target_r: &tgt_r,
            },
            matry_cfg,
            1,
            None,
            None,
        )
        .unwrap();
        assert_eq!(single_no_modal.len(), 1);
    }
}
