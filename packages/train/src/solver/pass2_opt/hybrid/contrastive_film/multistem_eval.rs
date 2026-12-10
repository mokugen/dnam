//! Batched multi-stem FiLM forward and reverse-time adjoint evaluator (`num_stems = 1 + K_rep`,
//! `K_rep <= 12`) over `WaveCoreCascadeInput` / `WaveCoreAdjointInput` and tapered
//! `1.5-entmax` disentanglement regularization (`#7`).

mod stem_backprop;
mod stem_pass;

use dnam_kernels::{
    CORE_OS_LIVE_LATENCY_1X, SOFT_RECT_EPS, SONA_V4_CORE_QUAD_BLOCK_AND_LOCAL, TINY_CROSSING_EPS,
};

use self::stem_backprop::{
    accumulate_film_quad_grads, backprop_stem_post_core, backprop_stem_pre_core,
};
use self::stem_pass::eval_stem_post_core;
pub(crate) use self::stem_pass::{active_tiles_for_quads, apply_film_to_quads, eval_stem_pre_core};
use crate::TrainError;
use crate::gpu::abi::{CORE_INPUT_VEC4_STRIDE, FEATURE_VEC4_STRIDE, QUAD_PARAMS_VEC4_STRIDE};
use crate::perceptual::contrastive_film::{
    DisentanglementConfig, eval_disentanglement_loss_and_vjp,
};
use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossWeights};
use crate::runner::{
    TrainRunner, WaveCoreAdjointInput, WaveCoreCascadeInput, pack_core_quad_params,
};
use crate::solver::model::SonaModelF64;
use crate::solver::model::cascade::pack_wave_quads_and_tiles;
use crate::solver::pass2_opt::eval::core_adj::{
    Pass2CoreQuadGrads, Pass2FullGrads, add_v4_tile_param_grads_to_quad,
    add_wave_tile_weight_grads, finalize_core_quad_zoh,
};

/// Number of per-(stem, lane) FiLM modulation entries:
/// `[g_oct, k_delta, adaa_delta, lru_bias_delta, out_gain_delta]`.
pub(crate) const FILM_LANE_STRIDE: usize = 5;
const G_OCT_LIMIT: f64 = 4.0;
const SVF_K_MIN: f64 = 0.02;
const SVF_K_MAX: f64 = 8.0;

const _: () = assert!(FILM_LANE_STRIDE == 5);

/// Per-stem FiLM delta vector state for `K_rep` non-`StarCenter` representative stems
/// (`delta_phi` for `StarCenter` stem `0` is identically `0.0`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PerStemFilmState {
    /// Number of non-`StarCenter` representative stems (`K_rep <= 12`).
    pub num_rep_stems: usize,
    /// Number of active `CoreQuad` lanes (`q_opt * 4`).
    pub num_lanes: usize,
    /// Row-major `[num_rep_stems, num_lanes, FILM_LANE_STRIDE]` FiLM modulation deltas.
    pub delta_phi: Vec<f64>,
}

impl PerStemFilmState {
    /// Allocates zero-initialized FiLM deltas for `num_rep_stems` and `q_opt` `CoreQuad`s.
    #[must_use]
    pub(crate) fn zeros(num_rep_stems: usize, q_opt: usize) -> Self {
        let num_lanes = q_opt * 4;
        Self {
            num_rep_stems,
            num_lanes,
            delta_phi: vec![0.0_f64; num_rep_stems * num_lanes * FILM_LANE_STRIDE],
        }
    }

    /// Ensures `num_lanes` matches an expanded Matryoshka `q_opt` while preserving existing lanes.
    pub(crate) fn resize_for_quads(&mut self, q_opt: usize) {
        let new_lanes = q_opt * 4;
        if new_lanes == self.num_lanes {
            return;
        }
        let old_stride = self.num_lanes * FILM_LANE_STRIDE;
        let new_stride = new_lanes * FILM_LANE_STRIDE;
        let copy_len = old_stride.min(new_stride);
        let mut next = vec![0.0_f64; self.num_rep_stems * new_stride];
        for s in 0..self.num_rep_stems {
            next[s * new_stride..s * new_stride + copy_len]
                .copy_from_slice(&self.delta_phi[s * old_stride..s * old_stride + copy_len]);
        }
        self.num_lanes = new_lanes;
        self.delta_phi = next;
    }

    #[inline]
    #[must_use]
    pub(super) fn lane_slice(&self, rep_idx: usize, lane: usize) -> &[f64] {
        let idx = (rep_idx * self.num_lanes + lane) * FILM_LANE_STRIDE;
        &self.delta_phi[idx..idx + FILM_LANE_STRIDE]
    }
}

/// Paired stereo dry input and target audio slice for one stem in batched multi-stem eval.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MultiStemAudioSlice<'a> {
    pub in_l: &'a [f64],
    pub in_r: &'a [f64],
    pub tgt_l: &'a [f64],
    pub tgt_r: &'a [f64],
}

/// Evaluation spec for [`eval_multistem_film_and_grad`].
pub(crate) struct MultiStemEvalSpec<'a> {
    pub runner: &'a TrainRunner,
    pub model: &'a SonaModelF64,
    pub film: &'a PerStemFilmState,
    pub stems: &'a [MultiStemAudioSlice<'a>],
    pub star_loss_eval: &'a SharedUattLossEvaluator,
    pub rep_loss_evals: &'a [SharedUattLossEvaluator],
    pub stem_weights: &'a [UattLossWeights],
    pub cosine_rep: &'a [Vec<f64>],
    pub disent_cfg: &'a DisentanglementConfig,
    pub phase_progress: f64,
    pub q_opt: usize,
    pub k_opt: usize,
}

/// Result returned by [`eval_multistem_film_and_grad`].
#[derive(Debug, Clone)]
pub(crate) struct MultiStemEvalOutcome {
    /// Total multi-stem objective (`mean_audio_loss + disent_loss`).
    pub total_loss: f64,
    /// Mean audio loss across all `1 + K_rep` stems.
    pub mean_audio_loss: f64,
    /// Shared parameter gradients wrt `θ_base`.
    pub base_grads: Pass2FullGrads,
    /// Per-stem FiLM delta gradients (`[K_rep, q_opt * 4, 5]`).
    pub grad_delta_phi: Vec<f64>,
}

fn validate_multistem_dims(
    context: &'static str,
    num_stems: usize,
    stem_weights_len: usize,
    film: &PerStemFilmState,
    rep_evals_len: usize,
    q_opt: usize,
) -> Result<(), TrainError> {
    if num_stems == 0 {
        return Err(TrainError::InvalidDimensions {
            context,
            expected: 1,
            actual: 0,
        });
    }
    if stem_weights_len != num_stems {
        return Err(TrainError::InvalidDimensions {
            context,
            expected: num_stems,
            actual: stem_weights_len,
        });
    }
    let num_rep = num_stems - 1;
    if film.num_rep_stems != num_rep || film.num_lanes != q_opt * 4 {
        return Err(TrainError::InvalidDimensions {
            context,
            expected: num_rep,
            actual: film.num_rep_stems,
        });
    }
    if rep_evals_len != num_rep {
        return Err(TrainError::InvalidDimensions {
            context,
            expected: num_rep,
            actual: rep_evals_len,
        });
    }
    Ok(())
}

/// Evaluates batched multi-stem FiLM forward + exact backward + tapered `1.5-entmax`
/// disentanglement regularization across `num_stems = 1 + K_rep`.
pub(crate) fn eval_multistem_film_and_grad(
    spec: &MultiStemEvalSpec<'_>,
) -> Result<MultiStemEvalOutcome, TrainError> {
    let num_stems = spec.stems.len();
    validate_multistem_dims(
        "eval_multistem_film_and_grad",
        num_stems,
        spec.stem_weights.len(),
        spec.film,
        spec.rep_loss_evals.len(),
        spec.q_opt,
    )?;
    let num_rep = num_stems - 1;

    let q_opt = spec.q_opt;
    let k_opt = spec.k_opt;
    let active_tiles = active_tiles_for_quads(q_opt);
    let n = spec.stems[0].in_l.len().min(spec.stems[0].in_r.len());
    let sr = if spec.model.sample_rate_hz.is_finite() && spec.model.sample_rate_hz > 0.0 {
        spec.model.sample_rate_hz
    } else {
        48_000.0
    };
    let os2x = sr <= 192_000.0;
    let os_lat = if os2x { CORE_OS_LIVE_LATENCY_1X } else { 0 };
    let n_eff = n + os_lat;
    let frames_core = if os2x { 2 * n_eff } else { n_eff };
    let rho_core = if os2x {
        0.5 * (48_000.0 / sr)
    } else {
        48_000.0 / sr
    };

    let mut pre_caches = Vec::with_capacity(num_stems);
    let stem_in_stride = q_opt * frames_core * CORE_INPUT_VEC4_STRIDE;
    let mut packed_base_in = Vec::with_capacity(num_stems * stem_in_stride);
    let mut packed_quads = Vec::with_capacity(num_stems * q_opt * QUAD_PARAMS_VEC4_STRIDE);
    let mut stem_quads_1x = Vec::with_capacity(num_stems);
    let mut stem_quads_core = Vec::with_capacity(num_stems);

    for (s, stem) in spec.stems.iter().enumerate() {
        let (pre, base_in) =
            eval_stem_pre_core(spec.runner, spec.model, stem.in_l, stem.in_r, q_opt)?;
        packed_base_in.extend_from_slice(&base_in);
        let q1x = apply_film_to_quads(spec.model.core_quads.as_slice(), spec.film, s, q_opt);
        let mut qcore = Vec::with_capacity(q_opt);
        for (q, quad1x) in q1x.iter().enumerate() {
            let block_idx = SONA_V4_CORE_QUAD_BLOCK_AND_LOCAL[q].0 as u32;
            let qc = quad1x.rescaled_for_rho(rho_core);
            let params = qc.to_v4_kernel_params_for_block(block_idx);
            packed_quads.extend_from_slice(&pack_core_quad_params(&params));
            qcore.push(qc);
        }
        stem_quads_1x.push(q1x);
        stem_quads_core.push(qcore);
        pre_caches.push(pre);
    }

    let (_, tile_descriptors) =
        pack_wave_quads_and_tiles(spec.model, q_opt, active_tiles, rho_core);

    let fwd = spec.runner.run_wave_core_cascade(&WaveCoreCascadeInput {
        num_frames: frames_core,
        num_quads: q_opt,
        num_stems,
        active_tiles,
        write_checkpoints: true,
        fixed_point_scan: false,
        soft_rect_eps: SOFT_RECT_EPS,
        tiny_crossing_eps: TINY_CROSSING_EPS,
        base_core_inputs: &packed_base_in,
        quad_params: &packed_quads,
        tile_descriptors: &tile_descriptors,
        has_prev: false,
        has_next: false,
        front_svf_params: None,
        front_seed_ckpt: None,
        wave_seed_ckpt: None,
    })?;

    let stem_feat_stride = q_opt * frames_core * FEATURE_VEC4_STRIDE;
    let inv_stems = 1.0 / (num_stems as f64);
    let mut packed_dl_feat = Vec::with_capacity(num_stems * stem_feat_stride);
    let mut base_grads = Pass2FullGrads::with_dims(q_opt, k_opt);
    let mut sum_audio_loss = 0.0_f64;
    let mut d_u_ro_l_all = Vec::with_capacity(num_stems);
    let mut d_u_ro_r_all = Vec::with_capacity(num_stems);

    for s in 0..num_stems {
        let feat_slice = &fwd.feature_outputs[s * stem_feat_stride..(s + 1) * stem_feat_stride];
        let post = eval_stem_post_core(spec.model, &pre_caches[s], feat_slice, q_opt, k_opt);
        let mut gl = vec![0.0_f64; n];
        let mut gr = vec![0.0_f64; n];
        let loss_eval = if s == 0 {
            spec.star_loss_eval
        } else {
            &spec.rep_loss_evals[s - 1]
        };
        let loss_res = loss_eval.eval_and_adjoint(
            &post.pred_l,
            &post.pred_r,
            &spec.stem_weights[s],
            Some(&mut gl),
            Some(&mut gr),
        )?;
        sum_audio_loss += loss_res.total;
        for g in &mut gl {
            *g *= inv_stems;
        }
        for g in &mut gr {
            *g *= inv_stems;
        }
        let (dl_feat, du_l, du_r) = backprop_stem_post_core(
            spec.model,
            &pre_caches[s],
            &post,
            feat_slice,
            (&gl, &gr),
            (q_opt, k_opt),
            &mut base_grads,
        );
        packed_dl_feat.extend_from_slice(&dl_feat);
        d_u_ro_l_all.push(du_l);
        d_u_ro_r_all.push(du_r);
    }

    let adj = spec.runner.run_wave_core_adjoint(&WaveCoreAdjointInput {
        num_frames: frames_core,
        num_quads: q_opt,
        num_stems,
        active_tiles,
        soft_rect_eps: SOFT_RECT_EPS,
        tiny_crossing_eps: TINY_CROSSING_EPS,
        core_inputs: &fwd.core_inputs,
        quad_params: &packed_quads,
        tile_checkpoints: &fwd.tile_checkpoints,
        d_loss_d_features: &packed_dl_feat,
        feature_outputs: &fwd.feature_outputs,
        tile_descriptors: &tile_descriptors,
        has_prev: false,
        has_next: false,
        deferred_tile_partials: false,
        collect_cb: false,
        front_svf_params: None,
        front_svf_inputs: None,
        front_svf_checkpoints: None,
        front_svf_outputs: None,
        front_exit_adj: None,
        wave_exit_adj: None,
    })?;

    add_wave_tile_weight_grads(
        spec.model,
        q_opt,
        active_tiles,
        &adj.tile_weight_grads,
        &mut base_grads.tiles,
    );

    let num_tiles = frames_core.div_ceil(256);
    let stem_param_stride = q_opt * num_tiles * QUAD_PARAMS_VEC4_STRIDE;
    let mut grad_delta_phi = vec![0.0_f64; spec.film.delta_phi.len()];
    for s in 0..num_stems {
        let stem_pgrads = &adj.param_grads[s * stem_param_stride..(s + 1) * stem_param_stride];
        let mut g_quads_s = vec![Pass2CoreQuadGrads::default(); q_opt];
        for q in 0..q_opt {
            let block_idx = SONA_V4_CORE_QUAD_BLOCK_AND_LOCAL[q].0 as u32;
            for tile in 0..num_tiles {
                let off = (q * num_tiles + tile) * QUAD_PARAMS_VEC4_STRIDE;
                add_v4_tile_param_grads_to_quad(
                    &stem_quads_core[s][q],
                    block_idx,
                    stem_pgrads,
                    off,
                    &mut g_quads_s[q],
                );
            }
            finalize_core_quad_zoh(&stem_quads_1x[s][q], rho_core, &mut g_quads_s[q]);
        }
        accumulate_film_quad_grads(
            spec.model.core_quads.as_slice(),
            spec.film,
            s,
            q_opt,
            &g_quads_s,
            &mut base_grads.core_quads,
            &mut grad_delta_phi,
        );

        let dl_in_slice = &adj.d_loss_d_inputs[s * stem_in_stride..(s + 1) * stem_in_stride];
        backprop_stem_pre_core(
            spec.runner,
            spec.model,
            &pre_caches[s],
            dl_in_slice,
            (&d_u_ro_l_all[s], &d_u_ro_r_all[s]),
            q_opt,
            &mut base_grads,
        )?;
    }

    let mut grad_disent = vec![0.0_f64; grad_delta_phi.len()];
    let disent_loss = if num_rep > 0 {
        eval_disentanglement_loss_and_vjp(
            &spec.film.delta_phi,
            spec.cosine_rep,
            spec.phase_progress,
            spec.disent_cfg,
            &mut grad_disent,
        )?
    } else {
        0.0
    };
    for (g, gd) in grad_delta_phi.iter_mut().zip(grad_disent.iter()) {
        *g += *gd;
    }

    let mean_audio_loss = sum_audio_loss * inv_stems;
    Ok(MultiStemEvalOutcome {
        total_loss: mean_audio_loss + disent_loss,
        mean_audio_loss,
        base_grads,
        grad_delta_phi,
    })
}

/// Forward-only evaluation spec for [`eval_multistem_audio_losses_only`].
pub(crate) struct MultiStemAudioEvalSpec<'a> {
    pub runner: &'a TrainRunner,
    pub model: &'a SonaModelF64,
    pub film: &'a PerStemFilmState,
    pub stems: &'a [MultiStemAudioSlice<'a>],
    pub star_loss_eval: &'a SharedUattLossEvaluator,
    pub rep_loss_evals: &'a [SharedUattLossEvaluator],
    pub stem_weights: &'a [UattLossWeights],
    pub q_opt: usize,
    pub k_opt: usize,
}

/// Evaluates batched multi-stem forward-only audio loss (mean across `1 + K_rep` stems and
/// `StarCenter` loss) without running backward BPTT.
pub(crate) fn eval_multistem_audio_losses_only(
    spec: &MultiStemAudioEvalSpec<'_>,
) -> Result<(f64, f64), TrainError> {
    let runner = spec.runner;
    let model = spec.model;
    let film = spec.film;
    let stems = spec.stems;
    let star_loss_eval = spec.star_loss_eval;
    let rep_loss_evals = spec.rep_loss_evals;
    let stem_weights = spec.stem_weights;
    let q_opt = spec.q_opt;
    let k_opt = spec.k_opt;
    let num_stems = stems.len();
    validate_multistem_dims(
        "eval_multistem_audio_losses_only",
        num_stems,
        stem_weights.len(),
        film,
        rep_loss_evals.len(),
        q_opt,
    )?;
    let active_tiles = active_tiles_for_quads(q_opt);
    let n = stems[0].in_l.len().min(stems[0].in_r.len());
    let sr = if model.sample_rate_hz.is_finite() && model.sample_rate_hz > 0.0 {
        model.sample_rate_hz
    } else {
        48_000.0
    };
    let os2x = sr <= 192_000.0;
    let os_lat = if os2x { CORE_OS_LIVE_LATENCY_1X } else { 0 };
    let n_eff = n + os_lat;
    let frames_core = if os2x { 2 * n_eff } else { n_eff };
    let rho_core = if os2x {
        0.5 * (48_000.0 / sr)
    } else {
        48_000.0 / sr
    };

    let mut pre_caches = Vec::with_capacity(num_stems);
    let mut packed_base_in =
        Vec::with_capacity(num_stems * q_opt * frames_core * CORE_INPUT_VEC4_STRIDE);
    let mut packed_quads = Vec::with_capacity(num_stems * q_opt * QUAD_PARAMS_VEC4_STRIDE);
    for (s, stem) in stems.iter().enumerate() {
        let (pre, base_in) = eval_stem_pre_core(runner, model, stem.in_l, stem.in_r, q_opt)?;
        packed_base_in.extend_from_slice(&base_in);
        let q1x = apply_film_to_quads(model.core_quads.as_slice(), film, s, q_opt);
        for (q, quad1x) in q1x.iter().enumerate() {
            let block_idx = SONA_V4_CORE_QUAD_BLOCK_AND_LOCAL[q].0 as u32;
            let qc = quad1x.rescaled_for_rho(rho_core);
            packed_quads.extend_from_slice(&pack_core_quad_params(
                &qc.to_v4_kernel_params_for_block(block_idx),
            ));
        }
        pre_caches.push(pre);
    }
    let (_, tile_descriptors) = pack_wave_quads_and_tiles(model, q_opt, active_tiles, rho_core);
    let fwd = runner.run_wave_core_cascade(&WaveCoreCascadeInput {
        num_frames: frames_core,
        num_quads: q_opt,
        num_stems,
        active_tiles,
        write_checkpoints: false,
        fixed_point_scan: false,
        soft_rect_eps: SOFT_RECT_EPS,
        tiny_crossing_eps: TINY_CROSSING_EPS,
        base_core_inputs: &packed_base_in,
        quad_params: &packed_quads,
        tile_descriptors: &tile_descriptors,
        has_prev: false,
        has_next: false,
        front_svf_params: None,
        front_seed_ckpt: None,
        wave_seed_ckpt: None,
    })?;
    let stem_feat_stride = q_opt * frames_core * FEATURE_VEC4_STRIDE;
    let mut sum = 0.0_f64;
    let mut star = 0.0_f64;
    for s in 0..num_stems {
        let feat_slice = &fwd.feature_outputs[s * stem_feat_stride..(s + 1) * stem_feat_stride];
        let post = eval_stem_post_core(model, &pre_caches[s], feat_slice, q_opt, k_opt);
        let loss_eval = if s == 0 {
            star_loss_eval
        } else {
            &rep_loss_evals[s - 1]
        };
        let res =
            loss_eval.eval_and_adjoint(&post.pred_l, &post.pred_r, &stem_weights[s], None, None)?;
        if s == 0 {
            star = res.total;
        }
        sum += res.total;
    }
    Ok((sum / (num_stems as f64), star))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perceptual::loss::UattLossConfig;
    use crate::solver::pass2_opt::eval::{
        Pass2AdjInput, assemble_pass2_gradients, eval_model_pass2_audio,
    };

    fn make_rich_test_model(sr: f64) -> SonaModelF64 {
        let mut model = SonaModelF64::new(sr);
        model.sense_in_l = [0.45, -0.2, 0.15, 0.1];
        model.sense_in_r = [-0.15, 0.5, 0.1, -0.2];
        model.sense_vca_w = [0.6, -0.4, 0.3, 0.2];
        model.crossbar_op_gains = [0.35, 0.0];
        model.phasor_freq_hz = [95.0, -180.0, 310.0, -520.0];
        model.carrier_basis_w[0] = [0.3, -0.2, 0.15, 0.1];
        model.op_p_to_core[0] = [0.18, -0.12, 0.09, 0.06];
        model.phasor_to_core[0] = [0.15, -0.14, 0.1, 0.05];
        model.op_n_pre_gamma_bc = 0.25;
        model.ro_pole_48k = 0.92;
        model.direct_s2_u_gain = [0.4, 0.35];
        model.direct_s2_hp_gain = [0.12, 0.10];
        model.pre_conv_u_gain = [0.18, 0.15];
        model.pre_conv_hp_gain = [0.06, -0.05];
        model.active_fir_taps = 4;
        model.fir_l[0] = 0.22;
        model.fir_l[1] = -0.08;
        model.fir_r[0] = 0.20;
        model.fir_r[1] = -0.06;
        model.active_kautz_pairs = 2;
        model.kautz[0].r_low = 0.72;
        model.kautz[0].theta = 0.38;
        model.kautz[0].b_gamma = 0.55;
        model.kautz[0].c_re_l = 0.14;
        model.kautz[0].c_re_r = 0.12;
        model.front_svf[0].front_svf_g = [0.3, 0.5, 0.8, 1.1];
        model.front_svf[0].front_c_lp = [0.25, -0.15, 0.1, 0.2];
        model.front_svf[0].front_c_bp = [-0.1, 0.2, -0.12, 0.15];
        model.front_svf[0].front_c_u = [0.5, 0.4, 0.35, 0.3];
        for q in 0..4 {
            model.core_quads[q].svf_g = [0.2 + 0.1 * (q as f64); 4];
            model.core_quads[q].svf_k = [0.7 + 0.05 * (q as f64); 4];
            model.core_quads[q].adaa_drive = [1.1, 0.8, 0.95, 0.7];
            model.w_ro[q * 4][6] = 0.14;
            model.w_ro[q * 4][7] = 0.12;
            model.w_ro[q * 4][0] = 0.09;
            model.w_ro[q * 4][1] = 0.08;
        }
        model.tiles[0].w_odd_4x4[0][0] = 0.2;
        model.tiles[1].w_even_4x4[0][0] = 0.16;
        model
    }

    #[test]
    fn test_multistem_num_stems_1_matches_single_stem_pass2_eval_and_grads() {
        let runner = TrainRunner::cpu();
        let sr = 48_000.0;
        let n = 160_usize;
        let in_l: Vec<f64> = (0..n).map(|t| 0.38 * ((t as f64) * 0.11).sin()).collect();
        let in_r: Vec<f64> = (0..n).map(|t| 0.34 * ((t as f64) * 0.15).cos()).collect();
        let tgt_l: Vec<f64> = (0..n).map(|t| 0.25 * ((t as f64) * 0.09).sin()).collect();
        let tgt_r: Vec<f64> = (0..n).map(|t| 0.22 * ((t as f64) * 0.13).cos()).collect();

        let model = make_rich_test_model(sr);
        let q_opt = 4_usize;
        let k_opt = 2_usize;
        let loss_cfg = UattLossConfig {
            sample_rate_hz: sr,
            warmup: 16,
            ..UattLossConfig::default()
        };
        let loss_eval =
            SharedUattLossEvaluator::new(&in_l, &tgt_l, &tgt_r, loss_cfg).expect("loss eval");
        let weights = UattLossWeights::default();

        let single_buf =
            eval_model_pass2_audio(&runner, &model, &in_l, &in_r, q_opt).expect("single");
        let mut s_gl = vec![0.0_f64; n];
        let mut s_gr = vec![0.0_f64; n];
        let s_loss = loss_eval
            .eval_and_adjoint(
                &single_buf.pred_l,
                &single_buf.pred_r,
                &weights,
                Some(&mut s_gl),
                Some(&mut s_gr),
            )
            .expect("single loss");
        let single_grads = assemble_pass2_gradients(
            &runner,
            &Pass2AdjInput {
                model: &model,
                in_l: &in_l,
                in_r: &in_r,
                buf: &single_buf,
                gl: &s_gl,
                gr: &s_gr,
                q_opt,
                k_opt,
            },
        )
        .expect("single grads");

        let film = PerStemFilmState::zeros(0, q_opt);
        let stems = [MultiStemAudioSlice {
            in_l: &in_l,
            in_r: &in_r,
            tgt_l: &tgt_l,
            tgt_r: &tgt_r,
        }];
        let disent_cfg = DisentanglementConfig::default();
        let multi = eval_multistem_film_and_grad(&MultiStemEvalSpec {
            runner: &runner,
            model: &model,
            film: &film,
            stems: &stems,
            star_loss_eval: &loss_eval,
            rep_loss_evals: &[],
            stem_weights: &[weights],
            cosine_rep: &[],
            disent_cfg: &disent_cfg,
            phase_progress: 0.2,
            q_opt,
            k_opt,
        })
        .expect("multi");

        assert!(
            (multi.total_loss - s_loss.total).abs() < 1e-8,
            "loss mismatch: multi={} single={}",
            multi.total_loss,
            s_loss.total
        );
        assert!(
            (multi.base_grads.d_w_ro[0][6] - single_grads.d_w_ro[0][6]).abs() < 1e-7,
            "w_ro grad mismatch: {} vs {}",
            multi.base_grads.d_w_ro[0][6],
            single_grads.d_w_ro[0][6]
        );
        assert!(
            (multi.base_grads.core_quads[0].svf_g[0] - single_grads.core_quads[0].svf_g[0]).abs()
                < 1e-6,
            "core_quads[0].svf_g[0] mismatch: {} vs {}",
            multi.base_grads.core_quads[0].svf_g[0],
            single_grads.core_quads[0].svf_g[0]
        );
        assert!(
            (multi.base_grads.front_svf[0].front_svf_g[0]
                - single_grads.front_svf[0].front_svf_g[0])
                .abs()
                < 1e-6,
            "front_svf grad mismatch: {} vs {}",
            multi.base_grads.front_svf[0].front_svf_g[0],
            single_grads.front_svf[0].front_svf_g[0]
        );
        assert!(
            (multi.base_grads.tiles[0].w_odd_4x4[0][0] - single_grads.tiles[0].w_odd_4x4[0][0])
                .abs()
                < 1e-7,
            "tile grad mismatch"
        );
    }

    #[test]
    fn test_multistem_film_central_fd_parity_theta_and_delta_phi() {
        let runner = TrainRunner::cpu();
        let sr = 48_000.0;
        let n = 160_usize;
        let in_l: Vec<f64> = (0..n).map(|t| 0.35 * ((t as f64) * 0.11).sin()).collect();
        let in_r: Vec<f64> = (0..n).map(|t| 0.30 * ((t as f64) * 0.15).cos()).collect();
        let tgt0_l: Vec<f64> = (0..n).map(|t| 0.25 * ((t as f64) * 0.09).sin()).collect();
        let tgt0_r: Vec<f64> = (0..n).map(|t| 0.22 * ((t as f64) * 0.13).cos()).collect();
        let tgt1_l: Vec<f64> = (0..n).map(|t| 0.32 * ((t as f64) * 0.11).sin()).collect();
        let tgt1_r: Vec<f64> = (0..n).map(|t| 0.28 * ((t as f64) * 0.15).cos()).collect();
        let tgt2_l: Vec<f64> = (0..n).map(|t| 0.19 * ((t as f64) * 0.14).sin()).collect();
        let tgt2_r: Vec<f64> = (0..n).map(|t| 0.17 * ((t as f64) * 0.10).cos()).collect();

        let model = make_rich_test_model(sr);
        let q_opt = 4_usize;
        let k_opt = 2_usize;
        let loss_cfg = UattLossConfig {
            sample_rate_hz: sr,
            warmup: 16,
            ..UattLossConfig::default()
        };
        let star_loss =
            SharedUattLossEvaluator::new(&in_l, &tgt0_l, &tgt0_r, loss_cfg.clone()).expect("s0");
        let rep_losses = vec![
            SharedUattLossEvaluator::new(&in_l, &tgt1_l, &tgt1_r, loss_cfg.clone()).expect("s1"),
            SharedUattLossEvaluator::new(&in_l, &tgt2_l, &tgt2_r, loss_cfg).expect("s2"),
        ];
        let weights = UattLossWeights::default();
        let stems = [
            MultiStemAudioSlice {
                in_l: &in_l,
                in_r: &in_r,
                tgt_l: &tgt0_l,
                tgt_r: &tgt0_r,
            },
            MultiStemAudioSlice {
                in_l: &in_l,
                in_r: &in_r,
                tgt_l: &tgt1_l,
                tgt_r: &tgt1_r,
            },
            MultiStemAudioSlice {
                in_l: &in_l,
                in_r: &in_r,
                tgt_l: &tgt2_l,
                tgt_r: &tgt2_r,
            },
        ];
        let mut film = PerStemFilmState::zeros(2, q_opt);
        film.delta_phi[0] = 0.15;
        film.delta_phi[1] = -0.08;
        film.delta_phi[2] = 0.12;
        film.delta_phi[3] = 0.05;
        film.delta_phi[4] = -0.09;
        let rep_stride = q_opt * 4 * FILM_LANE_STRIDE;
        film.delta_phi[rep_stride + 5] = -0.18;
        film.delta_phi[rep_stride + 6] = 0.11;
        film.delta_phi[rep_stride + 9] = 0.14;

        let cosine_rep = vec![vec![1.0, 0.2], vec![0.2, 1.0]];
        let disent_cfg = DisentanglementConfig {
            num_lanes: q_opt * 4,
            lane_stride: FILM_LANE_STRIDE,
            ..DisentanglementConfig::default()
        };

        let out = eval_multistem_film_and_grad(&MultiStemEvalSpec {
            runner: &runner,
            model: &model,
            film: &film,
            stems: &stems,
            star_loss_eval: &star_loss,
            rep_loss_evals: &rep_losses,
            stem_weights: &[weights; 3],
            cosine_rep: &cosine_rep,
            disent_cfg: &disent_cfg,
            phase_progress: 0.3,
            q_opt,
            k_opt,
        })
        .expect("eval");

        let eval_at = |m: &SonaModelF64, f: &PerStemFilmState| -> f64 {
            let mut g_d = vec![0.0_f64; f.delta_phi.len()];
            let dl = eval_disentanglement_loss_and_vjp(
                &f.delta_phi,
                &cosine_rep,
                0.3,
                &disent_cfg,
                &mut g_d,
            )
            .expect("disent");
            let (al, _) = eval_multistem_audio_losses_only(&MultiStemAudioEvalSpec {
                runner: &runner,
                model: m,
                film: f,
                stems: &stems,
                star_loss_eval: &star_loss,
                rep_loss_evals: &rep_losses,
                stem_weights: &[weights; 3],
                q_opt,
                k_opt,
            })
            .expect("audio");
            al + dl
        };

        let eps = 1.0e-3_f64;
        type ModelGradCheck = (&'static str, f64, fn(&mut SonaModelF64, f64));
        let base_checks: [ModelGradCheck; 4] = [
            ("w_ro[0][6]", out.base_grads.d_w_ro[0][6], |m, d| {
                m.w_ro[0][6] += d;
            }),
            (
                "core_quads[0].svf_g[0]",
                out.base_grads.core_quads[0].svf_g[0],
                |m, d| {
                    m.core_quads[0].svf_g[0] += d;
                },
            ),
            (
                "core_quads[0].svf_k[0]",
                out.base_grads.core_quads[0].svf_k[0],
                |m, d| {
                    m.core_quads[0].svf_k[0] += d;
                },
            ),
            (
                "core_quads[0].out_gain[0]",
                out.base_grads.core_quads[0].out_gain[0],
                |m, d| {
                    m.core_quads[0].out_gain[0] += d;
                },
            ),
        ];
        for (name, ana, mut_fn) in base_checks {
            let (mut mp, mut mm) = (model.clone(), model.clone());
            mut_fn(&mut mp, eps);
            mut_fn(&mut mm, -eps);
            let fd = (eval_at(&mp, &film) - eval_at(&mm, &film)) / (2.0 * eps);
            let scale = ana.abs().max(fd.abs()).max(1.0e-3);
            assert!(
                (ana - fd).abs() < 3.0e-2 * scale,
                "theta_base {name}: ana={ana} fd={fd}"
            );
        }

        for &(idx, label) in &[
            (0_usize, "stem1.lane0.g_oct"),
            (1_usize, "stem1.lane0.k_delta"),
            (2_usize, "stem1.lane0.adaa_delta"),
            (3_usize, "stem1.lane0.lru_bias_delta"),
            (4_usize, "stem1.lane0.out_gain_delta"),
            (rep_stride + 5, "stem2.lane1.g_oct"),
            (rep_stride + 9, "stem2.lane1.out_gain_delta"),
        ] {
            let mut fp = film.clone();
            let mut fm = film.clone();
            fp.delta_phi[idx] += eps;
            fm.delta_phi[idx] -= eps;
            let fd = (eval_at(&model, &fp) - eval_at(&model, &fm)) / (2.0 * eps);
            let ana = out.grad_delta_phi[idx];
            let scale = ana.abs().max(fd.abs()).max(1.0e-3);
            assert!(
                (ana - fd).abs() < 3.0e-2 * scale,
                "delta_phi {label}: ana={ana} fd={fd}"
            );
        }
    }

    #[test]
    fn test_eval_multistem_audio_losses_only_rejects_mismatched_film_lanes() {
        let runner = TrainRunner::cpu();
        let sr = 48_000.0;
        let n = 128_usize;
        let sig: Vec<f64> = (0..n).map(|t| 0.25 * ((t as f64) * 0.1).sin()).collect();
        let model = make_rich_test_model(sr);
        let loss_cfg = UattLossConfig {
            sample_rate_hz: sr,
            warmup: 16,
            ..UattLossConfig::default()
        };
        let star_loss = SharedUattLossEvaluator::new(&sig, &sig, &sig, loss_cfg.clone()).unwrap();
        let rep_loss = SharedUattLossEvaluator::new(&sig, &sig, &sig, loss_cfg).unwrap();
        let stems = [
            MultiStemAudioSlice {
                in_l: &sig,
                in_r: &sig,
                tgt_l: &sig,
                tgt_r: &sig,
            },
            MultiStemAudioSlice {
                in_l: &sig,
                in_r: &sig,
                tgt_l: &sig,
                tgt_r: &sig,
            },
        ];
        let small_film = PerStemFilmState::zeros(1, 4);
        let err = eval_multistem_audio_losses_only(&MultiStemAudioEvalSpec {
            runner: &runner,
            model: &model,
            film: &small_film,
            stems: &stems,
            star_loss_eval: &star_loss,
            rep_loss_evals: &[rep_loss],
            stem_weights: &[UattLossWeights::default(); 2],
            q_opt: 10,
            k_opt: 2,
        })
        .expect_err("mismatched film lanes must return InvalidDimensions error");
        assert!(matches!(err, TrainError::InvalidDimensions { .. }));
    }
}
