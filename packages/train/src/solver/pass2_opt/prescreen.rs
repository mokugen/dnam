//! Phase 2A generic Sobol/log-spaced prescreening and Top-K diverse basin selection
//! (`ref[train.pipeline.backbone-trajectory-opt]`, `REQ-1.9`).

mod polish;
mod seeds;
mod select;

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
    init_universal_multiscale_core_quads, seed_pass1_inert_defaults, unpack_prescreen_seed,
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

    let chosen_seeds = select::select_diverse_top_k_seeds(&seed_table, n_seeds, &ranked, k_keep);

    let eval_ti = if config.use_progressive_matryoshka && config.active_quads > 4 {
        0
    } else {
        tier_index_for_quads(config.active_quads.clamp(1, 10))
    };
    let target_ti = tier_index_for_quads(config.active_quads.clamp(1, 10));
    let sync_top = eval_ti == target_ti;
    let q_count = TIER_QUADS[eval_ti];
    let m = n.min(4_096);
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
        let mut loss = prefix_loss
            .eval_and_adjoint(&pred_l, &pred_r, &w0, None, None)?
            .total;
        if loss.is_finite() {
            loss = polish::polish_prescreen_svf_drive(&ctx, &mut cand, eval_ti, sync_top, loss)?;
        }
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

    let eval_prefix_loss = |cand: &SonaModelF64| -> Result<f64, TrainError> {
        let view = materialize_tier_view(cand, eval_ti);
        let (pred_l, pred_r) = eval_model_pass2_audio_pred_only(
            runner,
            &view,
            prefix_pairs.in_l,
            prefix_pairs.in_r,
            q_count,
        )?;
        Ok(prefix_loss
            .eval_and_adjoint(&pred_l, &pred_r, &w0, None, None)?
            .total)
    };

    if has_pass1_modal {
        let seeded_base = seed_pass1_inert_defaults(
            base_model,
            Some(&seed_table),
            ranked[0].0,
            (n_seeds, config.prescreen_seed_offset, config.sample_rate_hz),
        );
        let mut baseline = seeded_base.clone();
        let loss = eval_prefix_loss(&baseline)?;
        if loss.is_finite() {
            let _ = refresh_tier_readouts_varpro(&ctx, &mut baseline, eval_ti, sync_top)?;
            let b_loss = eval_prefix_loss(&baseline)?;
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
    if base_model.sense_vca_s_slope.abs() > 1.0e-6 {
        let mut clean_sense = base_model.clone();
        clean_sense.direct_s2_u_gain = [1.0, 1.0];
        let _ = refresh_tier_readouts_varpro(&ctx, &mut clean_sense, eval_ti, sync_top)?;
        let s_loss = eval_prefix_loss(&clean_sense)?;
        if s_loss.is_finite() {
            out.push(PrescreenCandidate {
                model: clean_sense,
                seed_index: usize::MAX - 1,
                loss: s_loss,
            });
        }
    }

    let mut best_cand_ref = out.iter().min_by(|a, b| a.loss.total_cmp(&b.loss)).cloned();
    let mut best_so_far = best_cand_ref.as_ref().map_or(f64::INFINITY, |c| c.loss);
    let pass1_opn_active =
        base_model.op_n_pre_zoh_hold_depth > 1.0e-6 || base_model.op_n_pre_beta_q > 1.0e-6;
    let mut op_n_probes: Vec<(bool, f64, f64, f64, f64)> = Vec::new();
    if base_model.op_n_pre_zoh_hold_depth > 1.0e-6 {
        let z = base_model.op_n_pre_zoh_hold_depth;
        if has_pass1_modal {
            for &(kappa, gamma, beta) in &[
                (0.85, 0.75, 0.0),
                (0.99, 1.0, 0.0),
                (0.85, 0.75, 4.0),
                (0.85, 0.75, 6.0),
                (0.99, 1.0, 4.0),
                (0.99, 1.0, 6.0),
            ] {
                op_n_probes.push((false, z, kappa, gamma, beta));
            }
            for z_alt in [0.50_f64, 0.75, 0.875, 0.9375] {
                if (z_alt - z).abs() > 0.02 {
                    op_n_probes.push((false, z_alt, 0.85, 0.75, 4.0));
                }
            }
        } else {
            for &(kappa, gamma, beta) in &[
                (0.85, 0.75, 0.0),
                (0.99, 1.0, 0.0),
                (0.85, 0.75, 3.5),
                (0.85, 0.75, 5.0),
                (0.85, 0.75, 6.5),
                (0.99, 1.0, 3.5),
                (0.99, 1.0, 5.0),
                (0.99, 1.0, 6.5),
            ] {
                op_n_probes.push((false, z, kappa, gamma, beta));
                op_n_probes.push((true, z, kappa, gamma, beta));
            }
            for z_alt in [0.50_f64, 0.75, 0.875, 0.9375] {
                if (z_alt - z).abs() > 0.02 {
                    op_n_probes.push((true, z_alt, 0.85, 0.75, 5.0));
                }
            }
        }
    } else if best_so_far > 1.0e-4 || base_model.op_n_pre_gamma_bc > 1.0e-6 {
        for z in [0.50_f64, 0.75, 0.875, 0.9375] {
            op_n_probes.push((false, z, 0.85, 0.75, 0.0));
            op_n_probes.push((false, z, 0.99, 1.0, 5.0));
            op_n_probes.push((true, z, 0.85, 0.75, 5.0));
            op_n_probes.push((true, z, 0.99, 1.0, 6.5));
            op_n_probes.push((true, z, 0.99, 1.0, 3.5));
        }
        op_n_probes.push((true, 0.0, 0.0, 0.75, 3.5));
        op_n_probes.push((true, 0.0, 0.0, 0.75, 5.0));
        op_n_probes.push((true, 0.0, 0.0, 1.0, 6.5));
        op_n_probes.push((false, 0.0, 0.0, 0.75, 5.0));
    }
    if !op_n_probes.is_empty() {
        if !pass1_opn_active && let Some(w_cand) = best_cand_ref.clone() {
            let mut clean_ref = w_cand.model.clone();
            clean_ref.op_n_pre_zoh_hold_depth = 0.0;
            clean_ref.op_n_pre_kappa_h = 0.0;
            clean_ref.op_n_pre_gamma_bc = 0.0;
            clean_ref.op_n_pre_beta_q = 0.0;
            let _ = refresh_tier_readouts_varpro(&ctx, &mut clean_ref, eval_ti, sync_top)?;
            let r_loss = eval_prefix_loss(&clean_ref)?;
            if r_loss.is_finite() && r_loss < best_so_far {
                let refreshed = PrescreenCandidate {
                    model: clean_ref,
                    seed_index: w_cand.seed_index,
                    loss: r_loss,
                };
                best_so_far = r_loss;
                best_cand_ref = Some(refreshed.clone());
                if let Some(existing) = out.iter_mut().find(|c| {
                    c.seed_index == refreshed.seed_index && (c.loss - w_cand.loss).abs() <= 1.0e-12
                }) {
                    *existing = refreshed;
                }
            }
        }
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
        let top_winner = best_cand_ref.as_ref().map(|c| (&c.model, c.seed_index));
        for &(use_winner, zoh, kappa, gamma, beta) in &op_n_probes {
            let (base_ref, seed_idx) = if use_winner && let Some((w_model, w_seed)) = top_winner {
                (w_model, w_seed)
            } else {
                (&proto, ranked[0].0)
            };
            let mut cand = base_ref.clone();
            cand.op_n_pre_zoh_hold_depth = zoh;
            cand.op_n_pre_kappa_h = kappa;
            cand.op_n_pre_gamma_bc = gamma;
            cand.op_n_pre_beta_q = beta;
            let _ = refresh_tier_readouts_varpro(&ctx, &mut cand, eval_ti, sync_top)?;
            let c_loss = eval_prefix_loss(&cand)?;
            let admit_probe = c_loss.is_finite()
                && (pass1_opn_active || !best_so_far.is_finite() || c_loss < best_so_far * 0.70);
            if admit_probe {
                out.push(PrescreenCandidate {
                    model: cand,
                    seed_index: seed_idx,
                    loss: c_loss,
                });
            }
        }
    }

    out.sort_by(|a, b| a.loss.total_cmp(&b.loss));
    let clean_sense_pos = out.iter().position(|c| c.seed_index == usize::MAX - 1);
    let clean_sense_kept =
        clean_sense_pos.and_then(|pos| (pos >= k_keep.min(2)).then(|| out[pos].clone()));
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
        let mut seen_seeds = Vec::with_capacity(out.len());
        out.retain(|cand| {
            if seen_seeds.contains(&cand.seed_index) {
                false
            } else {
                seen_seeds.push(cand.seed_index);
                true
            }
        });
        out.truncate(k_keep);
    }
    if let Some(cs) = clean_sense_kept
        && k_keep >= 2
    {
        let slot = (k_keep.min(2) - 1).min(out.len().saturating_sub(1));
        out[slot] = cs;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_prescreen_top_k_diverse_covers_all_four_topologies_at_4k_window() {
        let runner = TrainRunner::cpu();
        let sr = 48_000.0_f64;
        let n = 8_192_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let s = (t as f64) / sr;
                0.30 * (core::f64::consts::TAU * 220.0 * s).sin()
                    + 0.25 * (core::f64::consts::TAU * 1_100.0 * s).cos()
                    + 0.15 * (core::f64::consts::TAU * 3_400.0 * s).sin()
            })
            .collect();
        let in_r = in_l.clone();
        let tgt_l: Vec<f64> = in_l.iter().map(|&x| (2.5 * x).tanh() * 0.6).collect();
        let tgt_r = tgt_l.clone();
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };
        let mut base = SonaModelF64::new(sr);
        base.active_fir_taps = 32;
        let cfg = Pass2OptConfig {
            sample_rate_hz: sr,
            use_progressive_matryoshka: true,
            active_quads: 10,
            warmup_frames: 64,
            ..Pass2OptConfig::default()
        };
        let out = prescreen_top_k_diverse(&runner, &base, pairs, cfg, 5, None).unwrap();
        assert!(
            out.len() >= 5,
            "expected at least 5 candidates, got {}",
            out.len()
        );
        for topo in 0..4_usize {
            assert!(
                out.iter()
                    .any(|c| c.seed_index < 10_000 && c.seed_index % 4 == topo),
                "expected filter topology {topo} in prescreen outputs, got {:?}",
                out.iter().map(|c| c.seed_index).collect::<Vec<_>>()
            );
        }
    }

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

    #[test]
    fn test_prescreen_escapes_beta_zero_on_quantized_zoh_svf_dry_and_skips_lti() {
        use core::f64::consts::{PI, SQRT_2, TAU};
        use dnam_kernels::{OpNPreV4Hoisted, OpNPreV4HotState};

        let runner = TrainRunner::cpu();
        let sr = 48_000.0_f64;
        let n = 2_048_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let p = (t as f64) / sr * TAU;
                0.35 * (240.0 * p).sin()
                    + 0.25 * (970.0 * p).cos()
                    + 0.18 * (2_350.0 * p).sin()
                    + 0.12 * (5_100.0 * p).cos()
            })
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|t| {
                let p = (t as f64) / sr * TAU;
                0.32 * (310.0 * p).cos()
                    + 0.24 * (1_180.0 * p).sin()
                    + 0.16 * (2_820.0 * p).cos()
                    + 0.11 * (4_700.0 * p).sin()
            })
            .collect();

        // 1. ZOH (6 kHz) + 6-bit quantizer (beta_q=5.0 -> 32 half-levels) + 8 kHz SVF + 20% dry blend.
        let mut kern = OpNPreV4HotState::zero();
        let hoisted =
            OpNPreV4Hoisted::from_params_with_zoh_depth(1.0, 0.875, 0.875, 5.0, 1.0, 1.0, 1.0);
        let g = (PI * 8_000.0 / sr).tan();
        let a1 = 1.0 / (1.0 + g * (g + SQRT_2));
        let a2 = g * a1;
        let a3 = g * a2;
        let (mut s1_l, mut s2_l, mut s1_r, mut s2_r) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        let mut tgt_l = Vec::with_capacity(n);
        let mut tgt_r = Vec::with_capacity(n);
        for t in 0..n {
            let (zl, zr) = kern.step_stereo(in_l[t] as f32, in_r[t] as f32, &hoisted);
            let step_svf = |u: f64, s1: &mut f64, s2: &mut f64| -> f64 {
                let v3 = u - *s2;
                let v1 = a1 * *s1 + a2 * v3;
                let v2 = *s2 + a2 * *s1 + a3 * v3;
                *s1 = 2.0 * v1 - *s1;
                *s2 = 2.0 * v2 - *s2;
                v2
            };
            let wl = step_svf(f64::from(zl), &mut s1_l, &mut s2_l);
            let wr = step_svf(f64::from(zr), &mut s1_r, &mut s2_r);
            tgt_l.push(0.2 * in_l[t] + 0.8 * wl);
            tgt_r.push(0.2 * in_r[t] + 0.8 * wr);
        }

        let mut base = SonaModelF64::new(sr);
        base.op_n_pre_gamma_bc = 0.5;
        base.op_n_pre_zoh_hold_depth = 0.875;
        base.op_n_pre_kappa_h = 0.75;
        base.op_n_pre_beta_q = 0.0;
        let cfg = Pass2OptConfig {
            num_prescreen_seeds: 16,
            warmup_frames: 64,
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
        let top = &cands[0].model;
        assert!(
            top.op_n_pre_beta_q >= 2.0 && top.op_n_pre_kappa_h >= 0.85,
            "expected beta_q>=2.0 & kappa_h>=0.85, got beta_q={} kappa_h={} zoh={}",
            top.op_n_pre_beta_q,
            top.op_n_pre_kappa_h,
            top.op_n_pre_zoh_hold_depth
        );

        // 2. Pure LTI 8 kHz SVF LPF with Pass-1 FIR active must NOT pick beta_q > 0.
        let (mut ls1_l, mut ls2_l, mut ls1_r, mut ls2_r) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        let mut lti_l = Vec::with_capacity(n);
        let mut lti_r = Vec::with_capacity(n);
        for t in 0..n {
            let step = |u: f64, s1: &mut f64, s2: &mut f64| -> f64 {
                let v3 = u - *s2;
                let v1 = a1 * *s1 + a2 * v3;
                let v2 = *s2 + a2 * *s1 + a3 * v3;
                *s1 = 2.0 * v1 - *s1;
                *s2 = 2.0 * v2 - *s2;
                v2
            };
            lti_l.push(step(in_l[t], &mut ls1_l, &mut ls2_l));
            lti_r.push(step(in_r[t], &mut ls1_r, &mut ls2_r));
        }
        let p1_lti = crate::solver::pass1_probe::run_pass1_probe_with_hint(
            &in_l,
            &in_r,
            &lti_l,
            &lti_r,
            crate::solver::pass1_probe::Pass1ProbeConfig {
                sample_rate_hz: sr,
                max_fir_taps: 32,
                max_kautz_pairs: 8,
                hint: None,
            },
        )
        .unwrap();
        let lti_cands = prescreen_top_k_diverse(
            &runner,
            &p1_lti.model,
            StereoTrainingPairs {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &lti_l,
                target_r: &lti_r,
            },
            cfg,
            4,
            None,
        )
        .unwrap();
        assert_eq!(
            lti_cands[0].model.op_n_pre_beta_q, 0.0,
            "LTI must not pick beta_q>0, got {}",
            lti_cands[0].model.op_n_pre_beta_q
        );

        // 3. Nonlinear HPF -> tanh -> LPF broadband multisine (no quantization/ZOH) must keep beta_q == 0.0.
        let centers = crate::losses::canonical_ltas_33_centers_hz();
        let make_bb = |ph: f64| -> Vec<f64> {
            (0..n)
                .map(|t| {
                    let sec = (t as f64) / sr;
                    centers
                        .iter()
                        .enumerate()
                        .map(|(b, &fc)| 0.024 * (TAU * fc * sec + ph + 0.27 * (b as f64)).sin())
                        .sum()
                })
                .collect()
        };
        let bb_l = make_bb(0.0);
        let bb_r = make_bb(0.2);
        let a_hp = (-TAU * 700.0 / sr).exp();
        let (mut st_hp_l, mut st_lp_l, mut st_hp_r, mut st_lp_r) = (0.0, 0.0, 0.0, 0.0);
        let (mut nl_l, mut nl_r) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for t in 0..n {
            st_hp_l = a_hp * st_hp_l + (1.0 - a_hp) * bb_l[t];
            st_lp_l = a1 * st_lp_l + (1.0 - a1) * (3.5 * (bb_l[t] - st_hp_l)).tanh();
            nl_l.push(0.35 * bb_l[t] + 0.30 * st_lp_l);
            st_hp_r = a_hp * st_hp_r + (1.0 - a_hp) * bb_r[t];
            st_lp_r = a1 * st_lp_r + (1.0 - a1) * (3.5 * (bb_r[t] - st_hp_r)).tanh();
            nl_r.push(0.35 * bb_r[t] + 0.30 * st_lp_r);
        }
        let nl_base = SonaModelF64::new(sr);
        let nl_cands = prescreen_top_k_diverse(
            &runner,
            &nl_base,
            StereoTrainingPairs {
                in_l: &bb_l,
                in_r: &bb_r,
                target_l: &nl_l,
                target_r: &nl_r,
            },
            cfg,
            4,
            None,
        )
        .unwrap();
        assert_eq!(
            nl_cands[0].model.op_n_pre_beta_q, 0.0,
            "non-quantized tanh target must not activate beta_q>0, got {}",
            nl_cands[0].model.op_n_pre_beta_q
        );
    }
}
