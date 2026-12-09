//! Periodic exact host `binary64` `uplo='U'` VarPro synchronization of strictly linear-in-output
//! readout weights during Pass-2 trajectory optimization, enforcing §2.2 Op-T separability and
//! strict monotone composite-loss non-regression (`ref[train.pipeline.backbone-trajectory-opt]`).

pub(super) mod basis;
mod bilinear_preconv;
mod residual;
mod tier_refresh;

pub(super) use residual::optimize_varpro_orthogonal_core_readouts;
pub(in crate::solver) use tier_refresh::materialize_tier_view;
pub(super) use tier_refresh::{
    reconstruct_pre_conv_stereo, refresh_tier_readouts_varpro,
    refresh_tier_readouts_varpro_with_options,
};

use crate::error::TrainError;
use crate::gpu::abi::FEATURE_VEC4_STRIDE;
use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossWeights};
use crate::runner::TrainRunner;

use super::super::model::cascade::{downsample_lane_2x_f64, sanitize_unit_f64};
use super::super::model::{NUM_FIR_TAPS_ULTRA, SonaModelF64, StereoTrainingPairs};
use super::eval::Pass2EvalBuffers;
#[cfg(test)]
use super::eval::{eval_model_pass2_audio, eval_model_pass2_audio_with_checkpoints};
use super::theta::{TIER_FIR_TAPS, TIER_KAUTZ, TIER_QUADS};
use basis::{
    ChannelReadoutSol, append_fir_cols, append_kautz_cols, build_core_and_fir_tail_ridge_rel,
    clamp_direct_s2_and_resolve_tail_with_ridge, compute_inverse_rms_sample_weights_f32,
    extract_kautz_basis_modes, scale_cols_in_place, solve_ls_column_system_with_tail_ridge,
    unpack_core_and_fir_sol,
};

/// Shared immutable context for periodic Pass-2 VarPro readout refreshes.
pub(super) struct VarProSyncCtx<'a> {
    pub runner: &'a TrainRunner,
    pub pairs: StereoTrainingPairs<'a>,
    pub loss_eval: &'a SharedUattLossEvaluator,
    pub weights: UattLossWeights,
    pub warmup: usize,
}

/// Onset delay in 48 kHz samples preceding `ModalConvolver` Kautz branches
/// (`CONVOLVER_KAUTZ_ONSET_DELAY_48K`), used to decouple Kautz modal residues from `FIR[16..]`.
const KAUTZ_ONSET_FIR_TAPS: usize = 16;
const _: () = assert!(KAUTZ_ONSET_FIR_TAPS == 16);

pub(in crate::solver::pass2_opt::varpro_sync) fn solve_channel_readouts(
    ctx: &VarProSyncCtx<'_>,
    view: &SonaModelF64,
    buf: &Pass2EvalBuffers,
    pre_conv_ch: &[f64],
    is_right: bool,
    tier_idx: usize,
) -> Result<ChannelReadoutSol, TrainError> {
    solve_channel_readouts_with_zero_core_opt(
        ctx,
        view,
        buf,
        pre_conv_ch,
        (&buf.onset_pre_l, &buf.onset_pre_r),
        is_right,
        tier_idx,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(in crate::solver::pass2_opt::varpro_sync) fn solve_channel_readouts_with_zero_core_opt(
    ctx: &VarProSyncCtx<'_>,
    view: &SonaModelF64,
    buf: &Pass2EvalBuffers,
    pre_conv_ch: &[f64],
    onset_pre_lr: (&[f64], &[f64]),
    is_right: bool,
    tier_idx: usize,
    zero_core_feature_cols: bool,
) -> Result<ChannelReadoutSol, TrainError> {
    let ti = tier_idx.min(3);
    let q_count = TIER_QUADS[ti];
    let n = ctx.pairs.aligned_len();
    let lat = buf.os_lat;
    let n_eff = n + lat;
    let w = ctx.warmup.min(n.saturating_sub(1));
    let w_eff = w + lat;
    let m = n - w;
    let ch = usize::from(is_right);
    let dry_mix = sanitize_unit_f64(view.tank_dry_mix, -2.0, 2.0, 1.0);
    let n_core = if buf.os2x {
        buf.core_ux_l.len()
    } else {
        buf.ux_l.len()
    };

    let active_fir = view
        .active_fir_taps
        .min(TIER_FIR_TAPS[ti])
        .min(NUM_FIR_TAPS_ULTRA);
    let active_k_cap = view
        .active_kautz_pairs
        .min(TIER_KAUTZ[ti])
        .min(view.kautz.len());
    let active_k_indices: Vec<usize> = (0..active_k_cap)
        .filter(|&k| view.kautz[k].r_low > 0.0 && view.kautz[k].b_gamma > 0.0)
        .collect();

    let n_rows = q_count * 4;
    let base_dim = 2 + 3 * n_rows;
    let max_extra =
        active_fir.max(KAUTZ_ONSET_FIR_TAPS.min(active_fir) + 2 * active_k_indices.len());
    let mut base_feats = Vec::with_capacity((base_dim + max_extra) * m);
    let mut base_anchors = Vec::with_capacity(base_dim + max_extra);

    let to_1x = |core_sig: &[f64]| -> Vec<f64> {
        if buf.os2x {
            downsample_lane_2x_f64(core_sig)
        } else {
            core_sig.to_vec()
        }
    };
    let mut push_base_col = |sig_1x: &[f64], scale: f64, old_val: f64| {
        let col_idx = base_anchors.len();
        for &v in &sig_1x[w_eff..n_eff] {
            base_feats.push((scale * v) as f32);
        }
        base_anchors.push((col_idx, old_val));
    };

    let c_ux: &[f64] = match (is_right, buf.os2x) {
        (false, true) => &buf.core_ux_l,
        (false, false) => &buf.ux_l,
        (true, true) => &buf.core_ux_r,
        (true, false) => &buf.ux_r,
    };
    let c_hp: &[f64] = if is_right {
        &buf.core_ro_hp_r
    } else {
        &buf.core_ro_hp_l
    };

    let ux_1x = to_1x(c_ux);
    let hp_1x = to_1x(c_hp);
    push_base_col(&ux_1x, dry_mix, view.direct_s2_u_gain[ch]);
    push_base_col(&hp_1x, dry_mix, view.direct_s2_hp_gain[ch]);

    if zero_core_feature_cols {
        for row in 0..n_rows {
            for &old_col in &[6_usize, 8, 10] {
                let col_idx = base_anchors.len();
                base_feats.resize(base_feats.len() + m, 0.0);
                base_anchors.push((col_idx, view.w_ro[row][old_col + ch]));
            }
        }
    } else {
        let mut lane_core = vec![0.0_f64; n_core];
        for row in 0..n_rows {
            let q = row / 4;
            let lane = row % 4;
            for (slot_pair, old_col) in [(2_usize, 6_usize), (4, 8), (0, 10)] {
                let slot = slot_pair + ch;
                for t in 0..n_core {
                    let fbase = (q * n_core + t) * FEATURE_VEC4_STRIDE;
                    lane_core[t] = f64::from(buf.cascade.feature_outputs[fbase + slot][lane]);
                }
                let lane_1x = to_1x(&lane_core);
                push_base_col(&lane_1x, dry_mix, view.w_ro[row][old_col + ch]);
            }
        }
    }

    let sw_f32 = compute_inverse_rms_sample_weights_f32(
        &ctx.pairs.target_l[w..n],
        &ctx.pairs.target_r[w..n],
        view.sample_rate_hz,
    );
    scale_cols_in_place(&mut base_feats, 0, &sw_f32);

    let existing_fir = if is_right { &view.fir_r } else { &view.fir_l };
    let tgt_slice = if is_right {
        &ctx.pairs.target_r[w..n]
    } else {
        &ctx.pairs.target_l[w..n]
    };
    let tgts_f32: Vec<f32> = tgt_slice
        .iter()
        .zip(sw_f32.iter())
        .map(|(&v, &w_i)| (v as f32) * w_i)
        .collect();

    if active_k_indices.is_empty() || active_fir <= KAUTZ_ONSET_FIR_TAPS {
        let feat_dim = base_dim + active_fir + 2 * active_k_indices.len();
        append_fir_cols(
            &mut base_feats,
            &mut base_anchors,
            pre_conv_ch,
            existing_fir,
            active_fir,
            (w_eff, n_eff, dry_mix),
        );
        if !active_k_indices.is_empty() {
            let modes = extract_kautz_basis_modes(
                view,
                &onset_pre_lr.0[..n_eff],
                &onset_pre_lr.1[..n_eff],
                active_k_cap,
                &active_k_indices,
                is_right,
            );
            append_kautz_cols(
                &mut base_feats,
                &mut base_anchors,
                view,
                &modes,
                &active_k_indices,
                (w_eff, n_eff, dry_mix, is_right),
            );
        }
        scale_cols_in_place(&mut base_feats, base_dim * m, &sw_f32);
        let tail_ridge = build_core_and_fir_tail_ridge_rel(base_dim, feat_dim, n_rows, active_fir);
        let sol = solve_ls_column_system_with_tail_ridge(
            ctx.runner,
            &base_feats,
            &tgts_f32,
            &base_anchors,
            &tail_ridge,
            m,
            feat_dim,
        )?;
        let sol = clamp_direct_s2_and_resolve_tail_with_ridge(
            ctx.runner,
            view,
            &base_feats,
            &tgts_f32,
            &base_anchors,
            &tail_ridge,
            (m, feat_dim),
            sol,
        )?;
        let (direct_s2_u, direct_s2_hp, w_ro_6_to_11, fir) =
            unpack_core_and_fir_sol(&sol, n_rows, active_fir);
        let k_off = base_dim + active_fir;
        let mut kautz_c_re = Vec::with_capacity(active_k_indices.len());
        let mut kautz_c_im = Vec::with_capacity(active_k_indices.len());
        for pos in 0..active_k_indices.len() {
            kautz_c_re.push(sanitize_unit_f64(sol[k_off + 2 * pos], -8.0, 8.0, 0.0));
            kautz_c_im.push(sanitize_unit_f64(sol[k_off + 2 * pos + 1], -8.0, 8.0, 0.0));
        }
        return Ok(ChannelReadoutSol {
            direct_s2_u,
            direct_s2_hp,
            w_ro_6_to_11,
            fir,
            kautz_indices: active_k_indices,
            kautz_c_re,
            kautz_c_im,
        });
    }

    // Two-stage onset-decoupled solve: Stage 1 solves onset FIR[0..16] + delayed Kautz so
    // FIR[16..] cannot absorb modal pole energy; Stage 2 solves FIR[0..active_fir] on the residual.
    let modes = extract_kautz_basis_modes(
        view,
        &onset_pre_lr.0[..n_eff],
        &onset_pre_lr.1[..n_eff],
        active_k_cap,
        &active_k_indices,
        is_right,
    );

    let base_anchor_len = base_anchors.len();
    let base_feat_len = base_feats.len();
    let s1_fir = KAUTZ_ONSET_FIR_TAPS;
    append_fir_cols(
        &mut base_feats,
        &mut base_anchors,
        pre_conv_ch,
        existing_fir,
        s1_fir,
        (w_eff, n_eff, dry_mix),
    );
    append_kautz_cols(
        &mut base_feats,
        &mut base_anchors,
        view,
        &modes,
        &active_k_indices,
        (w_eff, n_eff, dry_mix, is_right),
    );
    let s1_dim = base_dim + s1_fir + 2 * active_k_indices.len();
    scale_cols_in_place(&mut base_feats, base_feat_len, &sw_f32);
    let s1_tail_ridge = build_core_and_fir_tail_ridge_rel(base_dim, s1_dim, n_rows, s1_fir);
    let sol1 = solve_ls_column_system_with_tail_ridge(
        ctx.runner,
        &base_feats,
        &tgts_f32,
        &base_anchors,
        &s1_tail_ridge,
        m,
        s1_dim,
    )?;
    base_feats.truncate(base_feat_len);
    base_anchors.truncate(base_anchor_len);
    let k_off = base_dim + s1_fir;
    let mut kautz_c_re = Vec::with_capacity(active_k_indices.len());
    let mut kautz_c_im = Vec::with_capacity(active_k_indices.len());
    for pos in 0..active_k_indices.len() {
        kautz_c_re.push(sanitize_unit_f64(sol1[k_off + 2 * pos], -8.0, 8.0, 0.0));
        kautz_c_im.push(sanitize_unit_f64(sol1[k_off + 2 * pos + 1], -8.0, 8.0, 0.0));
    }

    let res_tgts_f32: Vec<f32> = (0..m)
        .map(|i| {
            let t = w_eff + i;
            let mut k_sum = 0.0_f64;
            for pos in 0..active_k_indices.len() {
                k_sum +=
                    2.0 * (kautz_c_re[pos] * modes[pos].0[t] - kautz_c_im[pos] * modes[pos].1[t]);
            }
            ((tgt_slice[i] - dry_mix * k_sum) as f32) * sw_f32[i]
        })
        .collect();

    append_fir_cols(
        &mut base_feats,
        &mut base_anchors,
        pre_conv_ch,
        existing_fir,
        active_fir,
        (w_eff, n_eff, dry_mix),
    );
    scale_cols_in_place(&mut base_feats, base_feat_len, &sw_f32);
    let s2_dim = base_dim + active_fir;
    let tail_ridge = build_core_and_fir_tail_ridge_rel(base_dim, s2_dim, n_rows, active_fir);
    let sol2 = solve_ls_column_system_with_tail_ridge(
        ctx.runner,
        &base_feats,
        &res_tgts_f32,
        &base_anchors,
        &tail_ridge,
        m,
        s2_dim,
    )?;
    let sol2 = clamp_direct_s2_and_resolve_tail_with_ridge(
        ctx.runner,
        view,
        &base_feats,
        &res_tgts_f32,
        &base_anchors,
        &tail_ridge,
        (m, s2_dim),
        sol2,
    )?;
    let (direct_s2_u, direct_s2_hp, w_ro_6_to_11, fir) =
        unpack_core_and_fir_sol(&sol2, n_rows, active_fir);

    Ok(ChannelReadoutSol {
        direct_s2_u,
        direct_s2_hp,
        w_ro_6_to_11,
        fir,
        kautz_indices: active_k_indices,
        kautz_c_re,
        kautz_c_im,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perceptual::loss::UattLossConfig;

    #[test]
    fn test_varpro_sync_recovers_1x_2x_linear_fir_kautz_and_gates_op_t() {
        use crate::losses::canonical_ltas_33_centers_hz;

        let runner = TrainRunner::cpu();
        let n = 1_024_usize;
        let warmup = 32_usize;
        let centers = canonical_ltas_33_centers_hz();
        let make_sig = |phase: f64| -> Vec<f64> {
            (0..n)
                .map(|t| {
                    let sec = (t as f64) / 48_000.0;
                    let mut acc = 0.0_f64;
                    for (b, &fc) in centers.iter().enumerate() {
                        acc += 0.03
                            * (core::f64::consts::TAU * fc * sec + phase + 0.41 * (b as f64)).sin();
                    }
                    acc
                })
                .collect()
        };
        let in_l = make_sig(0.0);
        let in_r = make_sig(0.8);

        let mut oracle = SonaModelF64::new(48_000.0);
        oracle.core_quads[0].svf_g = [0.12, 0.28, 0.65, 1.40];
        oracle.core_quads[0].tone_bp = [1.0, 0.6, 0.4, 0.8];
        oracle.core_quads[0].adaa_drive = [1.2, 1.8, 0.8, 2.2];
        oracle.core_quads[4].tone_dir = [0.8, -0.5, 0.4, -0.2];
        oracle.direct_s2_u_gain = [0.45, -0.35];
        oracle.w_ro[0][6] = 0.28;
        oracle.w_ro[0][7] = -0.22;
        oracle.pre_conv_u_gain = [0.6, 0.5];
        oracle.active_fir_taps = 4;
        oracle.fir_l[..4].copy_from_slice(&[0.35, -0.18, 0.11, -0.04]);
        oracle.fir_r[..4].copy_from_slice(&[-0.25, 0.20, -0.09, 0.05]);
        oracle.active_kautz_pairs = 1;
        oracle.kautz[0].r_low = 0.85;
        oracle.kautz[0].theta = 0.55;
        oracle.kautz[0].b_gamma = 0.8;
        oracle.kautz[0].c_re_l = 0.25;
        oracle.kautz[0].c_im_l = -0.15;
        oracle.kautz[0].c_re_r = -0.18;
        oracle.kautz[0].c_im_r = 0.22;

        for (tier_idx, q_count) in [(0_usize, 4_usize), (1_usize, 6_usize)] {
            let tgt_buf = eval_model_pass2_audio(&runner, &oracle, &in_l, &in_r, q_count).unwrap();
            let loss_eval = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
                StereoTrainingPairs {
                    in_l: &in_l,
                    in_r: &in_r,
                    target_l: &tgt_buf.pred_l,
                    target_r: &tgt_buf.pred_r,
                },
                None,
                None,
                UattLossConfig {
                    sample_rate_hz: 48_000.0,
                    warmup,
                    ..UattLossConfig::default()
                },
            )
            .unwrap();
            let ctx = VarProSyncCtx {
                runner: &runner,
                pairs: StereoTrainingPairs {
                    in_l: &in_l,
                    in_r: &in_r,
                    target_l: &tgt_buf.pred_l,
                    target_r: &tgt_buf.pred_r,
                },
                loss_eval: &loss_eval,
                weights: UattLossWeights::homotopy_at(1.0),
                warmup,
            };

            let mut fitted = oracle.clone();
            fitted.direct_s2_u_gain = [0.0; 2];
            fitted.w_ro = [[0.0; 12]; 40];
            fitted.fir_l = [0.0; NUM_FIR_TAPS_ULTRA];
            fitted.fir_r = [0.0; NUM_FIR_TAPS_ULTRA];
            fitted.kautz[0].c_re_l = 0.0;
            fitted.kautz[0].c_im_l = 0.0;
            fitted.kautz[0].c_re_r = 0.0;
            fitted.kautz[0].c_im_r = 0.0;

            let accepted = refresh_tier_readouts_varpro(&ctx, &mut fitted, tier_idx, true).unwrap();
            assert!(accepted, "tier {tier_idx} VarPro refresh should accept");
            let post_buf = eval_model_pass2_audio(&runner, &fitted, &in_l, &in_r, q_count).unwrap();
            let post_bd = loss_eval
                .eval_and_adjoint(&post_buf.pred_l, &post_buf.pred_r, &ctx.weights, None, None)
                .unwrap();
            let l2_num: f64 = post_buf.pred_l[warmup..]
                .iter()
                .zip(&tgt_buf.pred_l[warmup..])
                .map(|(a, b)| (a - b) * (a - b))
                .sum();
            let l2_den: f64 = tgt_buf.pred_l[warmup..]
                .iter()
                .map(|b| b * b)
                .sum::<f64>()
                .max(1.0e-12);
            assert!(
                post_bd.total < 1.0e-3 && (l2_num / l2_den) < 5.0e-6,
                "tier {tier_idx} VarPro failed: total={} phase_lock={} (esr_l={:.3e}) ltas_erb={} harm_fine={} dyn_env={} fm_spin={} env_ot={} oob={} rba={} | c_re_l={} (ora={}) c_im_l={} (ora={})",
                post_bd.total,
                post_bd.phase_lock,
                l2_num / l2_den,
                post_bd.ltas_erb,
                post_bd.harm_fine,
                post_bd.dyn_env,
                post_bd.fm_spin,
                post_bd.env_ot,
                post_bd.oob,
                post_bd.rba,
                fitted.kautz[0].c_re_l,
                oracle.kautz[0].c_re_l,
                fitted.kautz[0].c_im_l,
                oracle.kautz[0].c_im_l,
            );
            assert!(
                (fitted.kautz[0].c_im_l - oracle.kautz[0].c_im_l).abs() < 1.0e-2
                    && (fitted.kautz[0].c_re_r - oracle.kautz[0].c_re_r).abs() < 1.0e-2
            );

            // Running again at exact optimum preserves monotone non-regression.
            let second = refresh_tier_readouts_varpro(&ctx, &mut fitted, tier_idx, true).unwrap();
            let second_buf =
                eval_model_pass2_audio(&runner, &fitted, &in_l, &in_r, q_count).unwrap();
            let second_loss = loss_eval
                .eval_and_adjoint(
                    &second_buf.pred_l,
                    &second_buf.pred_r,
                    &ctx.weights,
                    None,
                    None,
                )
                .unwrap()
                .total;
            assert!(second_loss <= post_bd.total + 1.0e-12 || !second);
        }

        // §2.2 Op-T separability gate must return Ok(false) cleanly without mutating model.
        let mut coupled = oracle.clone();
        coupled.transport_quads[0].g_loop = 0.4;
        coupled.transport_quads[0].wet_tap_l = [0.5, 0.0, 0.0, 0.0];
        let tgt_c = eval_model_pass2_audio(&runner, &coupled, &in_l, &in_r, 4).unwrap();
        let loss_c = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            StereoTrainingPairs {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &tgt_c.pred_l,
                target_r: &tgt_c.pred_r,
            },
            None,
            None,
            UattLossConfig {
                sample_rate_hz: 48_000.0,
                warmup,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let ctx_c = VarProSyncCtx {
            runner: &runner,
            pairs: StereoTrainingPairs {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &tgt_c.pred_l,
                target_r: &tgt_c.pred_r,
            },
            loss_eval: &loss_c,
            weights: UattLossWeights::homotopy_at(1.0),
            warmup,
        };
        assert!(!refresh_tier_readouts_varpro(&ctx_c, &mut coupled, 0, true).unwrap());
    }

    #[test]
    fn test_varpro_sync_two_stage_preserves_8_kautz_modes_with_64_fir_taps() {
        use crate::losses::canonical_ltas_33_centers_hz;

        let runner = TrainRunner::cpu();
        let n = 1_536_usize;
        let warmup = 64_usize;
        let centers = canonical_ltas_33_centers_hz();
        let make_sig = |phase: f64| -> Vec<f64> {
            let n_f = n as f64;
            (0..n)
                .map(|t| {
                    let tf = t as f64;
                    let sec = tf / 48_000.0;
                    let tones: f64 = centers
                        .iter()
                        .enumerate()
                        .map(|(b, &fc)| {
                            0.018
                                * (core::f64::consts::TAU * fc * sec + phase + 0.31 * (b as f64))
                                    .sin()
                        })
                        .sum();
                    let prn = ((tf * 12.989_8 + phase * 78.233).sin() * 43_758.545_3).fract() - 0.5;
                    let chirp = 0.08
                        * (core::f64::consts::TAU * (40.0 * sec + 9_500.0 * sec * tf / n_f)
                            + phase)
                            .sin();
                    tones + 0.14 * prn + chirp
                })
                .collect()
        };
        let in_l = make_sig(0.0);
        let in_r = make_sig(0.9);

        const MODES: [(f64, f64, f64); 8] = [
            (0.945, 0.08, 0.18),
            (0.938, 0.19, -0.16),
            (0.930, 0.34, 0.15),
            (0.922, 0.55, -0.14),
            (0.912, 0.84, 0.13),
            (0.902, 1.22, -0.12),
            (0.892, 1.72, 0.11),
            (0.882, 2.32, -0.10),
        ];
        let mut oracle = SonaModelF64::new(48_000.0);
        oracle.pre_conv_u_gain = [1.0, 1.0];
        oracle.direct_s2_u_gain = [0.35, 0.35];
        oracle.active_fir_taps = 64;
        oracle.fir_l[0] = 0.25;
        oracle.fir_l[4] = -0.08;
        oracle.fir_r[0] = 0.25;
        oracle.fir_r[4] = -0.08;
        oracle.active_kautz_pairs = 8;
        for (k, &(r, th, c_re)) in MODES.iter().enumerate() {
            oracle.kautz[k].r_low = r;
            oracle.kautz[k].theta = th;
            oracle.kautz[k].b_gamma = (1.0 - r * r).sqrt();
            oracle.kautz[k].c_re_l = c_re;
            oracle.kautz[k].c_re_r = c_re;
        }
        let tgt_buf = eval_model_pass2_audio(&runner, &oracle, &in_l, &in_r, 6).unwrap();
        let loss_eval = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            StereoTrainingPairs {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &tgt_buf.pred_l,
                target_r: &tgt_buf.pred_r,
            },
            None,
            None,
            UattLossConfig {
                sample_rate_hz: 48_000.0,
                warmup,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let ctx = VarProSyncCtx {
            runner: &runner,
            pairs: StereoTrainingPairs {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &tgt_buf.pred_l,
                target_r: &tgt_buf.pred_r,
            },
            loss_eval: &loss_eval,
            weights: UattLossWeights::homotopy_at(1.0),
            warmup,
        };

        let mut fitted = oracle.clone();
        fitted.direct_s2_u_gain = [0.0; 2];
        fitted.fir_l = [0.0; NUM_FIR_TAPS_ULTRA];
        fitted.fir_r = [0.0; NUM_FIR_TAPS_ULTRA];
        for kp in &mut fitted.kautz[..8] {
            kp.c_re_l = 0.0;
            kp.c_im_l = 0.0;
            kp.c_re_r = 0.0;
            kp.c_im_r = 0.0;
        }
        assert!(refresh_tier_readouts_varpro(&ctx, &mut fitted, 1, true).unwrap());
        for k in 0..8 {
            assert!(
                fitted.kautz[k].c_re_l.abs() > 0.05,
                "mode {k} residue collapsed under 64-tap FIR: {}",
                fitted.kautz[k].c_re_l
            );
        }
        let post_buf = eval_model_pass2_audio(&runner, &fitted, &in_l, &in_r, 6).unwrap();
        let num: f64 = post_buf.pred_l[warmup..]
            .iter()
            .zip(&tgt_buf.pred_l[warmup..])
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        let den: f64 = tgt_buf.pred_l[warmup..]
            .iter()
            .map(|b| b * b)
            .sum::<f64>()
            .max(1.0e-12);
        assert!(num / den < 5.0e-5, "residual esr too high: {}", num / den);
    }

    #[test]
    fn test_orthogonal_pre_conv_recovers_delayed_lowpass_cubic() {
        use crate::losses::canonical_ltas_33_centers_hz;
        use crate::perceptual::loss::UattLossConfig;
        use core::f64::consts::TAU;

        let runner = TrainRunner::cpu();
        let sr = 48_000.0_f64;
        let n = 4_096_usize;
        let warmup = 64_usize;
        let centers = canonical_ltas_33_centers_hz();
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let sec = (t as f64) / sr;
                let env = 0.25 + 0.75 * (0.5 - 0.5 * (TAU * 3.0 * sec).cos());
                env * centers
                    .iter()
                    .enumerate()
                    .map(|(b, &fc)| 0.09 * (TAU * fc * sec + 0.37 * (b as f64)).sin())
                    .sum::<f64>()
            })
            .collect();
        let in_r = in_l.clone();
        let h_fir = [0.05_f64, 0.15, 0.30, 0.30, 0.15, 0.05];
        let mut nl_l = vec![0.0_f64; n];
        for t in 0..n {
            let d = 0.65 * in_l[t];
            nl_l[t] = d - 0.04 * d * d * d;
        }
        let mut tgt_l = vec![0.0_f64; n];
        for t in 0..n {
            for (k, &hk) in h_fir.iter().enumerate() {
                if t >= k {
                    tgt_l[t] += hk * nl_l[t - k];
                }
            }
        }
        let tgt_r = tgt_l.clone();
        let loss_eval = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            StereoTrainingPairs {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &tgt_l,
                target_r: &tgt_r,
            },
            None,
            None,
            UattLossConfig {
                sample_rate_hz: sr,
                warmup,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let ctx = VarProSyncCtx {
            runner: &runner,
            pairs: StereoTrainingPairs {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &tgt_l,
                target_r: &tgt_r,
            },
            loss_eval: &loss_eval,
            weights: UattLossWeights::homotopy_at(1.0),
            warmup,
        };
        let mut model = SonaModelF64::new(sr);
        model.pre_conv_u_gain = [1.0, 1.0];
        model.active_fir_taps = 64;
        model.fir_l[..h_fir.len()].copy_from_slice(&h_fir);
        model.fir_r[..h_fir.len()].copy_from_slice(&h_fir);
        model.core_quads[0].tone_dir = [1.0; 4];
        model.core_quads[0].adaa_drive = [0.25, 0.50, 1.0, 2.0];
        model.w_ro[0][6] = 0.15;
        model.w_ro[0][7] = 0.15;

        let pre_buf =
            eval_model_pass2_audio_with_checkpoints(&runner, &model, &in_l, &in_r, 4, false)
                .unwrap();
        let pre_loss = loss_eval
            .eval_and_adjoint(&pre_buf.pred_l, &pre_buf.pred_r, &ctx.weights, None, None)
            .unwrap()
            .total;
        assert!(optimize_varpro_orthogonal_core_readouts(&ctx, &mut model, 3, true).unwrap());
        let pre_after_ortho: f64 = (0..4).map(|r| model.w_ro[r][0].abs()).sum();
        assert!(
            pre_after_ortho > 0.005,
            "expected pre_conv w_ro > 0.005, got pre_after_ortho={pre_after_ortho} (w0={:?}, dir0={:?})",
            core::array::from_fn::<f64, 4, _>(|r| model.w_ro[r][0]),
            core::array::from_fn::<f64, 4, _>(|r| model.w_ro[r][6]),
        );
        let post_buf =
            eval_model_pass2_audio_with_checkpoints(&runner, &model, &in_l, &in_r, 4, false)
                .unwrap();
        let post_loss = loss_eval
            .eval_and_adjoint(&post_buf.pred_l, &post_buf.pred_r, &ctx.weights, None, None)
            .unwrap()
            .total;
        assert!(
            post_loss < 0.25 * pre_loss,
            "expected large pre_conv VarPro improvement: pre={pre_loss}, post={post_loss}"
        );
        let _refreshed = refresh_tier_readouts_varpro(&ctx, &mut model, 3, true).unwrap();
        let post_refresh_buf =
            eval_model_pass2_audio_with_checkpoints(&runner, &model, &in_l, &in_r, 4, false)
                .unwrap();
        let post_refresh_loss = loss_eval
            .eval_and_adjoint(
                &post_refresh_buf.pred_l,
                &post_refresh_buf.pred_r,
                &ctx.weights,
                None,
                None,
            )
            .unwrap()
            .total;
        assert!(
            post_refresh_loss <= post_loss + 1.0e-12,
            "expected monotone non-regression after refresh: post={post_loss}, after={post_refresh_loss}"
        );
        let dir_after_refresh: f64 = (0..4).map(|r| model.w_ro[r][6].abs()).sum();
        assert!(
            dir_after_refresh < 0.25,
            "expected blowup guard to prevent collinear direct_s2 inflation, got dir={:?}",
            core::array::from_fn::<f64, 4, _>(|r| model.w_ro[r][6]),
        );
        let pre_after_refresh: f64 = (0..4).map(|r| model.w_ro[r][0].abs()).sum();
        assert!(
            pre_after_refresh > 0.005,
            "expected pre_conv w_ro > 0.005 after refresh, got pre_after_refresh={pre_after_refresh}"
        );
    }

    fn solve_mono_test(
        runner: &TrainRunner,
        model: &SonaModelF64,
        in_s: &[f64],
        tgt_s: &[f64],
        warmup: usize,
    ) -> ChannelReadoutSol {
        let buf =
            eval_model_pass2_audio_with_checkpoints(runner, model, in_s, in_s, 4, false).unwrap();
        let (pre_l, _) = reconstruct_pre_conv_stereo(model, &buf, 4);
        let pairs = StereoTrainingPairs {
            in_l: in_s,
            in_r: in_s,
            target_l: tgt_s,
            target_r: tgt_s,
        };
        let loss = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            pairs,
            None,
            None,
            UattLossConfig {
                sample_rate_hz: model.sample_rate_hz,
                warmup,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let ctx = VarProSyncCtx {
            runner,
            pairs,
            loss_eval: &loss,
            weights: UattLossWeights::homotopy_at(1.0),
            warmup,
        };
        solve_channel_readouts(&ctx, model, &buf, &pre_l, false, 0).unwrap()
    }

    #[test]
    fn test_solve_channel_readouts_multilevel_and_silence() {
        use core::f64::consts::TAU;

        let (runner, sr, n, warmup) = (TrainRunner::cpu(), 48_000.0_f64, 2_048_usize, 64_usize);
        let q_amp = 10.0_f64.powf(-25.0 / 20.0);
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let amp = if t < n / 2 { q_amp } else { 1.0 };
                let sec = (t as f64) / sr;
                let prn = (((t as f64) * 12.989_8).sin() * 43_758.545_3).fract() - 0.5;
                amp * (0.5 * (TAU * 300.0 * sec).sin() + 0.3 * (TAU * 1_100.0 * sec).sin() + prn)
            })
            .collect();
        let mut oracle = SonaModelF64::new(sr);
        oracle.pre_conv_u_gain = [1.0, 1.0];
        oracle.direct_s2_u_gain = [0.75, 0.75];
        oracle.active_fir_taps = 16;
        oracle.fir_l[3] = 0.20;
        oracle.fir_r[3] = 0.20;
        let tgt_buf = eval_model_pass2_audio(&runner, &oracle, &in_l, &in_l, 4).unwrap();
        let mut model = oracle.clone();
        model.direct_s2_u_gain = [0.0; 2];
        model.fir_l = [0.0; NUM_FIR_TAPS_ULTRA];
        model.fir_r = [0.0; NUM_FIR_TAPS_ULTRA];
        let sol = solve_mono_test(&runner, &model, &in_l, &tgt_buf.pred_l, warmup);
        assert!((sol.direct_s2_u + sol.fir[0] - 0.75).abs() < 1.0e-3);
        assert!((sol.fir[3] - 0.20).abs() < 1.0e-3);

        let zeros = vec![0.0_f64; n];
        let sol_z = solve_mono_test(&runner, &model, &in_l, &zeros, warmup);
        assert!(sol_z.direct_s2_u.is_finite() && sol_z.direct_s2_hp.is_finite());
        assert!(sol_z.fir.iter().all(|v| v.is_finite()));
        assert!(
            sol_z
                .w_ro_6_to_11
                .iter()
                .all(|r| r.iter().all(|v| v.is_finite()))
        );
    }

    #[test]
    fn test_solve_channel_readouts_short_window_m8_does_not_panic() {
        let (runner, sr, n, warmup) = (TrainRunner::cpu(), 48_000.0_f64, 72_usize, 64_usize);
        let in_s: Vec<f64> = (0..n).map(|t| (0.1 * (t as f64)).sin()).collect();
        let mut model = SonaModelF64::new(sr);
        model.pre_conv_u_gain = [1.0, 1.0];
        model.active_fir_taps = 4;
        let sol = solve_mono_test(&runner, &model, &in_s, &in_s, warmup);
        assert!(sol.direct_s2_u.is_finite() && sol.fir.iter().all(|v| v.is_finite()));
    }
}
