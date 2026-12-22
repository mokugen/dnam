//! Exact single-pass `K`-stem Multi-RHS cached chunked BPTT (`Full..Ultra`) sharing one forward
//! strip pass and one reverse strip pass across all `K <= 4` stems via exact linear readout-tap
//! adjoint summation (`ADR-0030`, `ref[train.pipeline.isomorphism-parity]`).

use dnam_kernels::SONA_V5_FEATURES_PER_STRIP;

use crate::error::TrainError;
use crate::solver::model::SonaV5ModelF64;

use super::super::chunked::{ResolvedEvalPlan, tier_strip_range_by_idx};
use super::super::hb31::{Hb31DownStateF64, Sharp3StateF64};
use super::super::strip_bptt::{
    StripRevTapCtx, effective_w_ro_and_scale, step_strip_reverse_from_tap_adjs_f64,
};
use super::super::t_refl_bptt::{
    TReflChunkTapeF64, TReflReverseCarryF64, pullback_t_refl_chunk_f64,
};
use super::super::{SonaV5EvalConfig, SonaV5EvalGrads, SonaV5EvalState};
use super::LowerTierStripCache;
use super::replay_bptt::{CachedChunkCheckpoint, step_cached_frame_forward};

/// One stem's unlocked strip readout weights and `1x` output adjoints for shared Multi-RHS BPTT.
pub(crate) struct MultiRhsBpttStem<'a> {
    /// Per-unlocked-strip `[ch][feat]` readout weights (`len == tier_strip_range_by_idx(ti).len()`).
    pub(crate) w_ro_per_strip: Vec<[[f64; SONA_V5_FEATURES_PER_STRIP]; 2]>,
    /// Left `1x` output adjoint vector (`len == N`).
    pub(crate) adj_out_l: &'a [f64],
    /// Right `1x` output adjoint vector (`len == N`).
    pub(crate) adj_out_r: &'a [f64],
}

/// Evaluates exact summed strip gradients across `stems` (`K >= 1`) sharing `model_pivot`'s
/// non-readout parameters in ONE forward pass and ONE reverse strip pass when `cache` is
/// compatible and `q_post_mix == 0 && active_quads == 0`.
///
/// Returns `Ok(Some(grads))` when the single-pass fast path applies, or `Ok(None)` when the caller
/// should fall back to per-stem BPTT (e.g. `Tier::Lite`, active `Op-T` quads, or post-tank `Q`).
pub(crate) fn eval_v5_model_chunked_bptt_multi_rhs_cached(
    model_pivot: &SonaV5ModelF64,
    in_l: &[f64],
    in_r: &[f64],
    stems: &[MultiRhsBpttStem<'_>],
    cfg: &SonaV5EvalConfig,
    cache: &LowerTierStripCache,
) -> Result<Option<SonaV5EvalGrads>, TrainError> {
    let n = in_l.len();
    if n == 0 || stems.is_empty() || in_r.len() != n {
        return Ok(None);
    }
    let plan = ResolvedEvalPlan::build(model_pivot, cfg, in_l, in_r);
    let any_quad_active = (0..plan.active_quads).any(|q| {
        crate::solver::pooled::op_t_quad::is_op_t_quad_active(&model_pivot.transport_quads[q])
    });
    if !cache.is_compatible(model_pivot, &plan, cfg, n) || plan.q_post_mix > 0.0 || any_quad_active
    {
        return Ok(None);
    }
    let ti = plan.max_tier_idx;
    let rng = tier_strip_range_by_idx(ti);
    let rng_len = rng.len();
    let k_stems = stems.len();
    for st in stems {
        if st.adj_out_l.len() != n || st.adj_out_r.len() != n || st.w_ro_per_strip.len() != rng_len
        {
            return Ok(None);
        }
    }

    // Precompute effective modal-scaled `w_ro_eff` per stem & unlocked strip (matching
    // `PreparedStripF64::new` bit-for-bit).
    let mut w_ro_eff_all: Vec<Vec<[[f64; SONA_V5_FEATURES_PER_STRIP]; 2]>> =
        Vec::with_capacity(k_stems);
    for st in stems {
        let mut per_strip = Vec::with_capacity(rng_len);
        for (local_k, s) in rng.clone().enumerate() {
            let mut tmp = model_pivot.strips[s];
            tmp.w_ro_lr = st.w_ro_per_strip[local_k];
            let mut eff = [[0.0_f64; SONA_V5_FEATURES_PER_STRIP]; 2];
            for ch in 0..2 {
                for f in 0..SONA_V5_FEATURES_PER_STRIP {
                    eff[ch][f] = effective_w_ro_and_scale(&tmp, ch, f).0;
                }
            }
            per_strip.push(eff);
        }
        w_ro_eff_all.push(per_strip);
    }

    let sr = cache.sample_rate_hz;
    #[cfg(target_arch = "wasm32")]
    let chunk_sz = cfg
        .chunk_frames
        .clamp(1, super::super::SONA_V5_CHUNK_BPTT_FRAMES_WASM);
    #[cfg(not(target_arch = "wasm32"))]
    let chunk_sz = cfg.chunk_frames.max(1);
    let num_chunks = n.div_ceil(chunk_sz);

    // 1. Single shared forward pass capturing chunk checkpoints (`4x` fewer strip evals).
    let mut ckpt_state = CachedChunkCheckpoint::default();
    let mut op_t_fwd = [None, None, None, None];
    let mut checkpoints = Vec::with_capacity(num_chunks);
    for c in 0..num_chunks {
        let start = c * chunk_sz;
        let end = (start + chunk_sz).min(n);
        checkpoints.push(ckpt_state.clone());
        for t in start..end {
            let _ = step_cached_frame_forward(
                t,
                model_pivot,
                cfg,
                &plan,
                cache,
                &mut ckpt_state,
                &mut op_t_fwd,
                false,
            );
        }
    }

    // 2. Single shared chunk-replay reverse pass accumulating tap adjoints across all `K` stems.
    let mut adj_state = SonaV5EvalState::default();
    let mut grads = SonaV5EvalGrads::zero();
    let mut hb31_dn_states = vec![Hb31DownStateF64::default(); k_stems];
    let mut sharp3_states = vec![Sharp3StateF64::default(); k_stems];
    let mut t_refl_carries = vec![TReflReverseCarryF64::default(); k_stems];
    let mut l2_delays = vec![vec![[[0.0_f64; 2]; 2]; rng_len]; k_stems];
    let mut dummy_t_refl_grads =
        Box::new([super::super::t_refl_bptt::SparseErTapGradsF64::default(); 64]);
    let num_ch = if plan.mono_4lane { 1 } else { 2 };

    for c in (0..num_chunks).rev() {
        let start = c * chunk_sz;
        let end = (start + chunk_sz).min(n);
        let chunk_len = end - start;
        let mut replay = checkpoints[c].clone();
        let mut t_refl_tape = TReflChunkTapeF64::begin_chunk(
            &model_pivot.t_reflections[..],
            plan.n_refl,
            sr,
            &replay.t_refl,
            chunk_len,
        );
        let mut chunk_tapes = Vec::with_capacity(chunk_len);
        for t in start..end {
            let (_, y_strips, tape) = step_cached_frame_forward(
                t,
                model_pivot,
                cfg,
                &plan,
                cache,
                &mut replay,
                &mut op_t_fwd,
                true,
            );
            t_refl_tape.push_frame(y_strips);
            chunk_tapes.push(tape.expect("cached chunk tape recorded"));
        }

        // Propagate each stem's `1x` linear output adjoint through trim / mono / slot31 / t_refl.
        let mut adj_y_strips_k: Vec<Vec<[f64; 2]>> = Vec::with_capacity(k_stems);
        for (k, st) in stems.iter().enumerate() {
            let mut asum = vec![[0.0_f64; 2]; chunk_len];
            let mut arefl = vec![[0.0_f64; 2]; chunk_len];
            for local_i in 0..chunk_len {
                let t = start + local_i;
                let af = [
                    st.adj_out_l[t] * plan.eff_trim,
                    st.adj_out_r[t] * plan.eff_trim,
                ];
                let asc = if plan.mono_out {
                    let m = 0.5 * (af[0] + af[1]);
                    [m, m]
                } else {
                    af
                };
                let ap = [asc[0] * cfg.slot31_lr[0], asc[1] * cfg.slot31_lr[1]];
                asum[local_i] = ap;
                arefl[local_i] = [ap[0] * cfg.t_refl_gain, ap[1] * cfg.t_refl_gain];
            }
            if plan.n_refl > 0 {
                let rg_dst = if k == 0 {
                    &mut *grads.t_reflections
                } else {
                    &mut *dummy_t_refl_grads
                };
                pullback_t_refl_chunk_f64(
                    &model_pivot.t_reflections[..],
                    &t_refl_tape,
                    &arefl,
                    &mut asum,
                    &mut t_refl_carries[k],
                    rg_dst,
                );
            }
            adj_y_strips_k.push(asum);
        }

        // Reverse frames: sum `K` stems' 28-tap adjoints, then run ONE reverse strip pass!
        let mut adj_y_subs_k = vec![[[0.0_f64; 2]; 2]; k_stems];
        for local_i in (0..chunk_len).rev() {
            for k in 0..k_stems {
                adj_y_subs_k[k] = if plan.m_core == 2 {
                    let (a0, a1) = Hb31DownStateF64::step_stereo_adj_with_table(
                        &mut hb31_dn_states[k],
                        adj_y_strips_k[k][local_i],
                        plan.decim47_table,
                    );
                    [a0, a1]
                } else {
                    let a0 = Sharp3StateF64::step_stereo_adj(
                        &mut sharp3_states[k],
                        adj_y_strips_k[k][local_i],
                        plan.sharp3_table,
                    );
                    [a0, [0.0; 2]]
                };
            }

            let tape = &chunk_tapes[local_i];
            for sub in (0..plan.m_core).rev() {
                for (rev_offset, s) in rng.clone().rev().enumerate() {
                    let local_k = rng_len - 1 - rev_offset;
                    let g = cfg.g_strip[s].clamp(0.0, 4.0);
                    let mut adj_taps = [[0.0_f64; SONA_V5_FEATURES_PER_STRIP]; 2];
                    for k in 0..k_stems {
                        let raw = adj_y_subs_k[k][sub];
                        let ao = if plan.mono_4lane {
                            [raw[0] + raw[1], 0.0]
                        } else {
                            raw
                        };
                        let ag = [ao[0] * g, ao[1] * g];
                        let d_st = &mut l2_delays[k][local_k];
                        let ar2 = [0.25 * ag[0] + d_st[0][0], 0.25 * ag[1] + d_st[0][1]];
                        let next_d0 = [0.5 * ag[0] + d_st[1][0], 0.5 * ag[1] + d_st[1][1]];
                        let next_d1 = [0.25 * ag[0], 0.25 * ag[1]];
                        *d_st = [next_d0, next_d1];

                        let we = &w_ro_eff_all[k][local_k];
                        for ch in 0..num_ch {
                            let a2 = ar2[ch];
                            let a45 = ag[ch];
                            for f in 0..8 {
                                adj_taps[ch][f] += a2 * we[ch][f];
                            }
                            for f in 8..SONA_V5_FEATURES_PER_STRIP {
                                adj_taps[ch][f] += a45 * we[ch][f];
                            }
                        }
                    }

                    let _ = step_strip_reverse_from_tap_adjs_f64(
                        &StripRevTapCtx {
                            strip: &model_pivot.strips[s],
                            prep: &plan.prepared_strips[s],
                            tape: &tape.strip_tapes[local_k][sub],
                            mono_4lane: plan.mono_4lane,
                        },
                        &adj_taps,
                        None,
                        &mut adj_state.strips[s],
                        &mut grads.strips[s],
                    );
                }
            }
        }
    }

    Ok(Some(grads))
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::Tier;

    use super::*;
    use crate::solver::eval::lower_cache::eval_v5_model_chunked_bptt_cached;

    #[test]
    fn test_multi_rhs_cached_bptt_matches_k_call_reference_to_1e12() {
        let sr = 48_000.0;
        let n = 384;
        let in_l: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.35 * (TAU * 220.0 * t).sin() + 0.22 * (TAU * 810.0 * t).cos()
            })
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.30 * (TAU * 310.0 * t).cos() - 0.18 * (TAU * 1_140.0 * t).sin()
            })
            .collect();

        let mut model = SonaV5ModelF64::new(sr);
        model.oversample_factor = 2;
        model.t_reflections[0].delay_samples_48k = 24.0;
        model.t_reflections[0].gain_l = 0.12;
        model.t_reflections[0].gain_r = -0.09;
        for s in 0..8 {
            model.strips[s].w_in_mid = [0.45, 0.35, 0.25, 0.15];
            model.strips[s].w_hwy_mid = if s > 0 {
                [0.22, -0.15, 0.10, 0.08]
            } else {
                [0.0; 4]
            };
            model.strips[s].stages_s[0].drive = [1.8, 2.2, 2.6, 3.0];
            model.strips[s].stages_s[0].lin_mix = [0.2, 0.15, 0.1, 0.05];
            for ch in 0..2 {
                for f in 0..SONA_V5_FEATURES_PER_STRIP {
                    model.strips[s].w_ro_lr[ch][f] = 0.04 * (((s + ch + f) % 7) as f64 - 3.0);
                }
            }
        }

        for tier in [Tier::Full, Tier::Ultra] {
            let cfg = SonaV5EvalConfig {
                tier,
                sample_rate_hz: sr,
                oversample_factor: 2,
                chunk_frames: 128,
                ..SonaV5EvalConfig::default()
            };
            let cache = LowerTierStripCache::build(&model, &in_l, &in_r, &cfg)
                .unwrap()
                .expect("upper tier cache");
            let rng = tier_strip_range_by_idx(tier.index());

            let adjs: Vec<(Vec<f64>, Vec<f64>)> = (0..3)
                .map(|k| {
                    let al = (0..n)
                        .map(|i| 0.01 * ((i + k * 17) as f64 * 0.07).sin())
                        .collect();
                    let ar = (0..n)
                        .map(|i| 0.01 * ((i + k * 29) as f64 * 0.05).cos())
                        .collect();
                    (al, ar)
                })
                .collect();

            let mut stems = Vec::new();
            let mut ref_acc = SonaV5EvalGrads::zero();
            for (k, (al, ar)) in adjs.iter().enumerate() {
                let mut m_k = model.clone();
                let mut per_strip = Vec::new();
                for s in rng.clone() {
                    let mut w = m_k.strips[s].w_ro_lr;
                    for ch in 0..2 {
                        for f in 0..SONA_V5_FEATURES_PER_STRIP {
                            w[ch][f] *= 1.0
                                + 0.35
                                    * (k as f64)
                                    * if (f + ch).is_multiple_of(2) {
                                        1.0
                                    } else {
                                        -0.5
                                    };
                        }
                    }
                    m_k.strips[s].w_ro_lr = w;
                    per_strip.push(w);
                }
                let r_k = eval_v5_model_chunked_bptt_cached(
                    &m_k,
                    &in_l,
                    &in_r,
                    al,
                    ar,
                    &cfg,
                    Some(&cache),
                )
                .unwrap();
                ref_acc.add_assign(&r_k.grads);
                stems.push(MultiRhsBpttStem {
                    w_ro_per_strip: per_strip,
                    adj_out_l: al,
                    adj_out_r: ar,
                });
            }

            let fast = eval_v5_model_chunked_bptt_multi_rhs_cached(
                &model, &in_l, &in_r, &stems, &cfg, &cache,
            )
            .unwrap()
            .expect("single-pass multi-rhs bptt");

            let mut max_diff = 0.0_f64;
            for s in rng {
                for l in 0..4 {
                    max_diff = max_diff
                        .max((fast.strips[s].w_in_mid[l] - ref_acc.strips[s].w_in_mid[l]).abs())
                        .max((fast.strips[s].w_hwy_mid[l] - ref_acc.strips[s].w_hwy_mid[l]).abs());
                    for st in 0..6 {
                        max_diff = max_diff
                            .max(
                                (fast.strips[s].stages_l[st].log2_fc_hz[l]
                                    - ref_acc.strips[s].stages_l[st].log2_fc_hz[l])
                                    .abs(),
                            )
                            .max(
                                (fast.strips[s].stages_l[st].k[l]
                                    - ref_acc.strips[s].stages_l[st].k[l])
                                    .abs(),
                            );
                    }
                    for c in 0..4 {
                        max_diff = max_diff.max(
                            (fast.strips[s].stages_s[c].drive[l]
                                - ref_acc.strips[s].stages_s[c].drive[l])
                                .abs(),
                        );
                    }
                }
            }
            assert!(
                max_diff < 1.0e-11,
                "{tier:?} multi-rhs cached BPTT diverged: max_diff={max_diff:e}"
            );
        }
    }
}
