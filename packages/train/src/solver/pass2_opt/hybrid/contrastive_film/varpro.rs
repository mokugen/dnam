//! Multi-stem stacked host `uplo='U'` Cholesky VarPro synchronization (`#7`).
//!
//! Stacks `[StarCenter, rep_0..K_rep]` stems vertically into a single overdetermined
//! linear least-squares solve (`(1 + K_rep) * m` rows) with zero-anchored static `FIR`
//! taps so knob-varying EQ is forced into `CoreQuad` + `δφ_s` + `w_ro` instead of static `FIR`.

use dnam_kernels::{
    CORE_OS_LIVE_LATENCY_1X, MAX_CORE_QUADS_V4, MAX_PARALRU_R_F32, SOFT_RECT_EPS,
    SONA_V4_CORE_QUAD_BLOCK_AND_LOCAL, TINY_CROSSING_EPS,
};

use crate::TrainError;
use crate::gpu::abi::{CORE_INPUT_VEC4_STRIDE, QUAD_PARAMS_VEC4_STRIDE};
use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossWeights};
use crate::runner::{TrainRunner, WaveCoreCascadeInput, pack_core_quad_params};
use crate::solver::model::cascade::{
    downsample_lane_2x_f64, pack_wave_quads_and_tiles, sanitize_unit_f64,
};
use crate::solver::model::{NUM_FIR_TAPS_ULTRA, SonaModelF64};
use crate::solver::pass2_opt::adjoints::{
    eval_kautz_bank_stereo_v4_and_adjoint, eval_ro_pole_hp_and_adjoint,
};
use crate::solver::pass2_opt::eval::core_adj::active_opt_quads_for_core_quads;
use crate::solver::pass2_opt::op_t_quad::{has_wet_op_t_output, is_op_t_quad_active};
use crate::solver::pass2_opt::theta::TIER_QUADS;
use crate::solver::pass2_opt::varpro_sync::basis::solve_ls_column_system;
use crate::solver::pass2_opt::varpro_sync::materialize_tier_view;

use super::multistem_eval::{
    MultiStemAudioEvalSpec, MultiStemAudioSlice, PerStemFilmState, active_tiles_for_quads,
    apply_film_to_quads, eval_multistem_audio_losses_only, eval_stem_pre_core,
};

const TIER_FIR_CAPS: [usize; 4] = [32, 48, 96, 128];
const _: () = assert!(MAX_CORE_QUADS_V4 == 10);
const _: () = assert!(MAX_PARALRU_R_F32 > 0.0);

struct StemBasisSlice {
    u_down_l: Vec<f64>,
    u_down_r: Vec<f64>,
    hp_down_l: Vec<f64>,
    hp_down_r: Vec<f64>,
    pre_conv_l: Vec<f64>,
    pre_conv_r: Vec<f64>,
    odd_l: Vec<Vec<f64>>,
    odd_r: Vec<Vec<f64>>,
    even_l: Vec<Vec<f64>>,
    even_r: Vec<Vec<f64>>,
    lru_l: Vec<Vec<f64>>,
    lru_r: Vec<Vec<f64>>,
    res_tgt_l: Vec<f64>,
    res_tgt_r: Vec<f64>,
}

struct ChannelSolution {
    direct_s2_u: f64,
    direct_s2_hp: f64,
    w_ro_6_to_11: Vec<[f64; 3]>,
    fir: Vec<f64>,
}

/// Evaluation spec for [`refresh_multistem_varpro`].
pub(crate) struct MultiStemVarProSpec<'a> {
    pub runner: &'a TrainRunner,
    pub film: &'a PerStemFilmState,
    pub stems: &'a [MultiStemAudioSlice<'a>],
    pub rep_loss_evals: &'a [SharedUattLossEvaluator],
    pub star_loss_eval: &'a SharedUattLossEvaluator,
    pub stem_weights: &'a [UattLossWeights],
    pub warmup: usize,
    pub tier_idx: usize,
}

/// Refreshes strictly linear-in-output readouts (`direct_s2`, `w_ro[..][6..12]`, active early
/// `fir`) across all `num_stems = 1 + K_rep` stems jointly via stacked `uplo='U'` Cholesky,
/// zero-anchoring `fir` so stem-varying EQ shifts are expelled from static `FIR`.
pub(crate) fn refresh_multistem_varpro(
    model: &mut SonaModelF64,
    spec: &MultiStemVarProSpec<'_>,
) -> Result<bool, TrainError> {
    let runner = spec.runner;
    let film = spec.film;
    let stems = spec.stems;
    let rep_loss_evals = spec.rep_loss_evals;
    let star_loss_eval = spec.star_loss_eval;
    let stem_weights = spec.stem_weights;
    let warmup = spec.warmup;
    let ti = spec.tier_idx.min(3);
    let q_count = TIER_QUADS[ti];
    let num_stems = stems.len();
    let n = stems[0].in_l.len().min(stems[0].in_r.len());
    let dry_mix = sanitize_unit_f64(model.tank_dry_mix, -2.0, 2.0, 1.0);
    let active_opt = active_opt_quads_for_core_quads(q_count);
    let op_t_wet_or_loop = model.transport_quads[..active_opt]
        .iter()
        .any(|tq| has_wet_op_t_output(tq) || is_op_t_quad_active(tq) || tq.g_loop.abs() > 1.0e-9);
    if num_stems == 0 || op_t_wet_or_loop || n <= warmup + 4 || dry_mix.abs() < 1.0e-6 {
        return Ok(false);
    }

    let base_view = materialize_tier_view(model, ti);
    let active_fir = base_view
        .active_fir_taps
        .min(TIER_FIR_CAPS[ti])
        .min(NUM_FIR_TAPS_ULTRA);
    let k_opt = base_view.active_kautz_pairs.min(base_view.kautz.len());
    let active_tiles = active_tiles_for_quads(q_count);
    let sr = if base_view.sample_rate_hz.is_finite() && base_view.sample_rate_hz > 0.0 {
        base_view.sample_rate_hz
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

    let (prev_mean_loss, _) = eval_multistem_audio_losses_only(&MultiStemAudioEvalSpec {
        runner,
        model: &base_view,
        film,
        stems,
        star_loss_eval,
        rep_loss_evals,
        stem_weights,
        q_opt: q_count,
        k_opt,
    })?;
    if !prev_mean_loss.is_finite() {
        return Ok(false);
    }

    let mut pre_caches = Vec::with_capacity(num_stems);
    let mut packed_base_in =
        Vec::with_capacity(num_stems * q_count * frames_core * CORE_INPUT_VEC4_STRIDE);
    let mut packed_quads = Vec::with_capacity(num_stems * q_count * QUAD_PARAMS_VEC4_STRIDE);
    for (s, stem) in stems.iter().enumerate() {
        let (pre, base_in) = eval_stem_pre_core(runner, &base_view, stem.in_l, stem.in_r, q_count)?;
        packed_base_in.extend_from_slice(&base_in);
        let q1x = apply_film_to_quads(&base_view.core_quads, film, s, q_count);
        for (q, quad1x) in q1x.iter().enumerate() {
            let block_idx = SONA_V4_CORE_QUAD_BLOCK_AND_LOCAL[q].0 as u32;
            let qc = quad1x.rescaled_for_rho(rho_core);
            packed_quads.extend_from_slice(&pack_core_quad_params(
                &qc.to_v4_kernel_params_for_block(block_idx),
            ));
        }
        pre_caches.push(pre);
    }
    let (_, tile_descriptors) =
        pack_wave_quads_and_tiles(&base_view, q_count, active_tiles, rho_core);
    let fwd = runner.run_wave_core_cascade(&WaveCoreCascadeInput {
        num_frames: frames_core,
        num_quads: q_count,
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

    let n_rows = q_count * 4;
    let stem_feat_stride = q_count * frames_core * 6;
    let mut stem_slices = Vec::with_capacity(num_stems);
    for (s, stem) in stems.iter().enumerate() {
        let pre = &pre_caches[s];
        let feats = &fwd.feature_outputs[s * stem_feat_stride..(s + 1) * stem_feat_stride];
        let (hp_core_l, _) =
            eval_ro_pole_hp_and_adjoint(&pre.u_core_l, base_view.ro_pole_48k, rho_core, None, None);
        let (hp_core_r, _) =
            eval_ro_pole_hp_and_adjoint(&pre.u_core_r, base_view.ro_pole_48k, rho_core, None, None);

        let mut pre_ro_l = vec![0.0_f64; frames_core];
        let mut pre_ro_r = vec![0.0_f64; frames_core];
        let mut odd_l_core = vec![vec![0.0_f64; frames_core]; n_rows];
        let mut odd_r_core = vec![vec![0.0_f64; frames_core]; n_rows];
        let mut even_l_core = vec![vec![0.0_f64; frames_core]; n_rows];
        let mut even_r_core = vec![vec![0.0_f64; frames_core]; n_rows];
        let mut lru_l_core = vec![vec![0.0_f64; frames_core]; n_rows];
        let mut lru_r_core = vec![vec![0.0_f64; frames_core]; n_rows];
        for q in 0..q_count {
            for t in 0..frames_core {
                let f_base = (q * frames_core + t) * 6;
                let ll = feats[f_base];
                let lr = feats[f_base + 1];
                let ol = feats[f_base + 2];
                let or_ = feats[f_base + 3];
                let el = feats[f_base + 4];
                let er = feats[f_base + 5];
                for c in 0..4 {
                    let lane = q * 4 + c;
                    let w = &base_view.w_ro[lane];
                    odd_l_core[lane][t] = f64::from(ol[c]);
                    odd_r_core[lane][t] = f64::from(or_[c]);
                    even_l_core[lane][t] = f64::from(el[c]);
                    even_r_core[lane][t] = f64::from(er[c]);
                    lru_l_core[lane][t] = f64::from(ll[c]);
                    lru_r_core[lane][t] = f64::from(lr[c]);
                    pre_ro_l[t] += w[0] * odd_l_core[lane][t]
                        + w[2] * even_l_core[lane][t]
                        + w[4] * lru_l_core[lane][t];
                    pre_ro_r[t] += w[1] * odd_r_core[lane][t]
                        + w[3] * even_r_core[lane][t]
                        + w[5] * lru_r_core[lane][t];
                }
            }
        }
        for t in 0..frames_core {
            pre_ro_l[t] += base_view.pre_conv_u_gain[0] * pre.u_core_l[t]
                + base_view.pre_conv_hp_gain[0] * hp_core_l[t];
            pre_ro_r[t] += base_view.pre_conv_u_gain[1] * pre.u_core_r[t]
                + base_view.pre_conv_hp_gain[1] * hp_core_r[t];
        }

        let downsample_vec = |v: &[f64]| -> Vec<f64> {
            if os2x {
                downsample_lane_2x_f64(v)
            } else {
                v.to_vec()
            }
        };
        let pre_conv_l = downsample_vec(&pre_ro_l);
        let pre_conv_r = downsample_vec(&pre_ro_r);
        let u_down_l = downsample_vec(&pre.u_core_l);
        let u_down_r = downsample_vec(&pre.u_core_r);
        let hp_down_l = downsample_vec(&hp_core_l);
        let hp_down_r = downsample_vec(&hp_core_r);
        let odd_l: Vec<Vec<f64>> = odd_l_core.iter().map(|v| downsample_vec(v)).collect();
        let odd_r: Vec<Vec<f64>> = odd_r_core.iter().map(|v| downsample_vec(v)).collect();
        let even_l: Vec<Vec<f64>> = even_l_core.iter().map(|v| downsample_vec(v)).collect();
        let even_r: Vec<Vec<f64>> = even_r_core.iter().map(|v| downsample_vec(v)).collect();
        let lru_l: Vec<Vec<f64>> = lru_l_core.iter().map(|v| downsample_vec(v)).collect();
        let lru_r: Vec<Vec<f64>> = lru_r_core.iter().map(|v| downsample_vec(v)).collect();

        let (k_l, k_r, _) = eval_kautz_bank_stereo_v4_and_adjoint(
            &pre_conv_l,
            &pre_conv_r,
            &base_view.kautz[..k_opt],
            sr,
            None,
            None,
        );
        let res_tgt_l: Vec<f64> = (0..n)
            .map(|t| stem.tgt_l[t] - dry_mix * k_l[os_lat + t])
            .collect();
        let res_tgt_r: Vec<f64> = (0..n)
            .map(|t| stem.tgt_r[t] - dry_mix * k_r[os_lat + t])
            .collect();
        stem_slices.push(StemBasisSlice {
            u_down_l: u_down_l[os_lat..os_lat + n].to_vec(),
            u_down_r: u_down_r[os_lat..os_lat + n].to_vec(),
            hp_down_l: hp_down_l[os_lat..os_lat + n].to_vec(),
            hp_down_r: hp_down_r[os_lat..os_lat + n].to_vec(),
            pre_conv_l,
            pre_conv_r,
            odd_l: odd_l
                .into_iter()
                .map(|v| v[os_lat..os_lat + n].to_vec())
                .collect(),
            odd_r: odd_r
                .into_iter()
                .map(|v| v[os_lat..os_lat + n].to_vec())
                .collect(),
            even_l: even_l
                .into_iter()
                .map(|v| v[os_lat..os_lat + n].to_vec())
                .collect(),
            even_r: even_r
                .into_iter()
                .map(|v| v[os_lat..os_lat + n].to_vec())
                .collect(),
            lru_l: lru_l
                .into_iter()
                .map(|v| v[os_lat..os_lat + n].to_vec())
                .collect(),
            lru_r: lru_r
                .into_iter()
                .map(|v| v[os_lat..os_lat + n].to_vec())
                .collect(),
            res_tgt_l,
            res_tgt_r,
        });
    }

    let m_stem = n - warmup;
    let m_total = num_stems * m_stem;
    let solve_chan = |is_right: bool| -> Result<ChannelSolution, TrainError> {
        let ch = usize::from(is_right);
        let base_dim = 2 + 3 * n_rows;
        let total_dim = base_dim + active_fir;
        let mut feats = Vec::with_capacity(m_total * total_dim);
        let mut anchors: Vec<(usize, f64)> = Vec::with_capacity(total_dim);

        for sl in &stem_slices {
            let u = if is_right { &sl.u_down_r } else { &sl.u_down_l };
            for &val in &u[warmup..n] {
                feats.push((val * dry_mix) as f32);
            }
        }
        anchors.push((0, base_view.direct_s2_u_gain[ch]));

        for sl in &stem_slices {
            let hp = if is_right {
                &sl.hp_down_r
            } else {
                &sl.hp_down_l
            };
            for &val in &hp[warmup..n] {
                feats.push((val * dry_mix) as f32);
            }
        }
        anchors.push((1, base_view.direct_s2_hp_gain[ch]));

        for lane in 0..n_rows {
            for feat_kind in 0..3 {
                let col_idx = 2 + lane * 3 + feat_kind;
                for sl in &stem_slices {
                    let sig = match (is_right, feat_kind) {
                        (false, 0) => &sl.odd_l[lane],
                        (true, 0) => &sl.odd_r[lane],
                        (false, 1) => &sl.even_l[lane],
                        (true, 1) => &sl.even_r[lane],
                        (false, _) => &sl.lru_l[lane],
                        (true, _) => &sl.lru_r[lane],
                    };
                    for &val in &sig[warmup..n] {
                        feats.push((val * dry_mix) as f32);
                    }
                }
                anchors.push((col_idx, base_view.w_ro[lane][6 + feat_kind * 2 + ch]));
            }
        }

        for k in 0..active_fir {
            for sl in &stem_slices {
                let pc = if is_right {
                    &sl.pre_conv_r
                } else {
                    &sl.pre_conv_l
                };
                for t in warmup..n {
                    let t_eff = os_lat + t;
                    let v = if t_eff >= k {
                        pc[t_eff - k] * dry_mix
                    } else {
                        0.0
                    };
                    feats.push(v as f32);
                }
            }
            anchors.push((base_dim + k, 0.0));
        }

        let mut tgts = Vec::with_capacity(m_total);
        for sl in &stem_slices {
            let rt = if is_right {
                &sl.res_tgt_r
            } else {
                &sl.res_tgt_l
            };
            for &v in &rt[warmup..n] {
                tgts.push(v as f32);
            }
        }

        let sol = solve_ls_column_system(runner, &feats, &tgts, &anchors, m_total, total_dim)?;
        let direct_s2_u = sanitize_unit_f64(sol[0], -8.0, 8.0, base_view.direct_s2_u_gain[ch]);
        let direct_s2_hp = sanitize_unit_f64(sol[1], -8.0, 8.0, base_view.direct_s2_hp_gain[ch]);
        let mut w_ro_6_to_11 = Vec::with_capacity(n_rows);
        for lane in 0..n_rows {
            let off = 2 + lane * 3;
            w_ro_6_to_11.push([
                sanitize_unit_f64(sol[off], -16.0, 16.0, base_view.w_ro[lane][6 + ch]),
                sanitize_unit_f64(sol[off + 1], -16.0, 16.0, base_view.w_ro[lane][8 + ch]),
                sanitize_unit_f64(sol[off + 2], -16.0, 16.0, base_view.w_ro[lane][10 + ch]),
            ]);
        }
        let fir: Vec<f64> = (0..active_fir)
            .map(|k| sanitize_unit_f64(sol[base_dim + k], -8.0, 8.0, 0.0))
            .collect();
        Ok(ChannelSolution {
            direct_s2_u,
            direct_s2_hp,
            w_ro_6_to_11,
            fir,
        })
    };

    let sol_l = solve_chan(false)?;
    let sol_r = solve_chan(true)?;

    for alpha in [1.0_f64, 0.5, 0.25, 0.125] {
        let mut cand = model.clone();
        cand.direct_s2_u_gain[0] =
            (1.0 - alpha) * cand.direct_s2_u_gain[0] + alpha * sol_l.direct_s2_u;
        cand.direct_s2_u_gain[1] =
            (1.0 - alpha) * cand.direct_s2_u_gain[1] + alpha * sol_r.direct_s2_u;
        cand.direct_s2_hp_gain[0] =
            (1.0 - alpha) * cand.direct_s2_hp_gain[0] + alpha * sol_l.direct_s2_hp;
        cand.direct_s2_hp_gain[1] =
            (1.0 - alpha) * cand.direct_s2_hp_gain[1] + alpha * sol_r.direct_s2_hp;
        for lane in 0..n_rows {
            cand.w_ro[lane][6] =
                (1.0 - alpha) * cand.w_ro[lane][6] + alpha * sol_l.w_ro_6_to_11[lane][0];
            cand.w_ro[lane][8] =
                (1.0 - alpha) * cand.w_ro[lane][8] + alpha * sol_l.w_ro_6_to_11[lane][1];
            cand.w_ro[lane][10] =
                (1.0 - alpha) * cand.w_ro[lane][10] + alpha * sol_l.w_ro_6_to_11[lane][2];
            cand.w_ro[lane][7] =
                (1.0 - alpha) * cand.w_ro[lane][7] + alpha * sol_r.w_ro_6_to_11[lane][0];
            cand.w_ro[lane][9] =
                (1.0 - alpha) * cand.w_ro[lane][9] + alpha * sol_r.w_ro_6_to_11[lane][1];
            cand.w_ro[lane][11] =
                (1.0 - alpha) * cand.w_ro[lane][11] + alpha * sol_r.w_ro_6_to_11[lane][2];
        }
        for k in 0..active_fir {
            cand.fir_l[k] = (1.0 - alpha) * cand.fir_l[k] + alpha * sol_l.fir[k];
            cand.fir_r[k] = (1.0 - alpha) * cand.fir_r[k] + alpha * sol_r.fir[k];
        }
        cand.tier_overrides[ti] = None;
        let cand_view = materialize_tier_view(&cand, ti);
        let (cand_mean, _) = eval_multistem_audio_losses_only(&MultiStemAudioEvalSpec {
            runner,
            model: &cand_view,
            film,
            stems,
            star_loss_eval,
            rep_loss_evals,
            stem_weights,
            q_opt: q_count,
            k_opt,
        })?;
        if cand_mean.is_finite() && cand_mean <= prev_mean_loss {
            *model = cand;
            return Ok(true);
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use super::*;
    use crate::perceptual::loss::UattLossConfig;

    #[test]
    fn test_multistem_varpro_expels_seeded_fir() {
        let runner = TrainRunner::cpu();
        let sr = 48_000.0;
        let n = 512_usize;
        let warmup = 32_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|t| 0.35 * (2.0 * PI * 350.0 * (t as f64) / sr).sin())
            .collect();
        let in_r = in_l.clone();
        let tgt0: Vec<f64> = in_l.iter().map(|v| 0.8 * v).collect();
        let tgt1: Vec<f64> = in_l.iter().map(|v| 0.4 * v).collect();

        let mut model = SonaModelF64::new(sr);
        model.active_fir_taps = 16;
        for k in 0..16 {
            model.fir_l[k] = 0.2 * (-0.25 * (k as f64)).exp();
            model.fir_r[k] = 0.2 * (-0.25 * (k as f64)).exp();
        }
        let before: f64 = model.fir_l[..16].iter().map(|v| v * v).sum();
        assert!(before > 0.05);

        let loss_cfg = UattLossConfig {
            sample_rate_hz: sr,
            warmup,
            ..UattLossConfig::default()
        };
        let s0 = SharedUattLossEvaluator::new(&in_l, &tgt0, &tgt0, loss_cfg.clone()).unwrap();
        let s1 = SharedUattLossEvaluator::new(&in_l, &tgt1, &tgt1, loss_cfg).unwrap();
        let stems = [
            MultiStemAudioSlice {
                in_l: &in_l,
                in_r: &in_r,
                tgt_l: &tgt0,
                tgt_r: &tgt0,
            },
            MultiStemAudioSlice {
                in_l: &in_l,
                in_r: &in_r,
                tgt_l: &tgt1,
                tgt_r: &tgt1,
            },
        ];
        let film = PerStemFilmState::zeros(1, 4);
        let weights = UattLossWeights::default();
        let rep_evals = [s1];
        let ok = refresh_multistem_varpro(
            &mut model,
            &MultiStemVarProSpec {
                runner: &runner,
                film: &film,
                stems: &stems,
                rep_loss_evals: &rep_evals,
                star_loss_eval: &s0,
                stem_weights: &[weights; 2],
                warmup,
                tier_idx: 0,
            },
        )
        .unwrap();
        let after: f64 = model.fir_l[..16].iter().map(|v| v * v).sum();
        assert!(ok && after < 1e-6, "ok={ok} before={before} after={after}");
    }
}
