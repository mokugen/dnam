//! Audio-block extraction and wire residual evaluation for `< 1 ms` Factored Block-Kronecker
//! `z_head` functional-`VarPro` polish (`ADR-0030`, `REQ-5.6`,
//! `ref[train.pipeline.control-projection-fit]`).

use dnam_kernels::{SONA_V5_FEATURES_PER_STRIP, SONA_V5_MASTER_4X_PDC};
use dnam_vm::bin::{
    AFARS_Z_HEAD_DIM, AfarsTargetId, AfarsTargetKind, ControlBusAfarsV5Wire, DNBN_FLAG_STEREO_OUT,
};
use dnam_vm::control::afars::eval_afars_wire_point_f32;

use crate::error::TrainError;
use crate::solver::eval::{CORE_PDC_LIVE_2X, SonaV5EvalConfig, eval_v5_model_forward};
use crate::solver::model::SonaV5ModelF64;
use crate::solver::pooled::is_op_t_quad_active;
use crate::solver::varpro::{
    DryGuideZoneWeights, Erb36WhiteningFilter, SonaV5BasisMatrix, extract_v5_basis_matrix_1x,
    extract_v5_basis_matrix_master4x, filter_basis_by_t_reflections,
};
use crate::wide_gram::uplo_u_index;

use super::super::super::ctrl_latch::{AppliedAfarsModelF64, apply_afars_targets_to_model_f64};
use super::super::super::stem::{AfarsControlMeta, AfarsControlStem};
use super::{
    KRONECKER_SWEEP_BLOCK_FRAMES, KroneckerAudioBlock, KroneckerZHeadPolishConfig,
    MAX_KRONECKER_BLOCKS,
};

const DUAL_LIVE_WEIGHT: f64 = 0.15;
const DUAL_MASTER_WEIGHT: f64 = 0.85;
const SILENT_DRY_POSE_RMS_THRESHOLD: f64 = 5.0e-4;
const _: () = assert!((DUAL_LIVE_WEIGHT + DUAL_MASTER_WEIGHT) == 1.0);

#[inline]
fn has_active_post_nl_for_m4_stack(model: &SonaV5ModelF64, cfg: &SonaV5EvalConfig) -> bool {
    if model.pooled_q.post_mix > 0.0 || model.pooled_p.crossbar_op_gains[1].abs() > 1.0e-12 {
        return true;
    }
    if cfg.wet_scale != 0.0 {
        let n_q = SonaV5ModelF64::tier_transport_quad_count(cfg.tier);
        if (0..n_q).any(|q| is_op_t_quad_active(&model.transport_quads[q])) {
            return true;
        }
    }
    false
}

#[inline]
fn stereo_rms(l: &[f64], r: &[f64], is_stereo: bool) -> f64 {
    let n = l.len().min(r.len());
    if n == 0 {
        return 0.0;
    }
    let mut e = 0.0_f64;
    for i in 0..n {
        e += l[i] * l[i];
        if is_stereo {
            e += r[i] * r[i];
        }
    }
    let denom = if is_stereo {
        2.0 * (n as f64)
    } else {
        n as f64
    };
    (e / denom).sqrt()
}

#[inline]
fn rel_db(tgt_rms: f64, pivot_rms: f64) -> Option<f64> {
    if pivot_rms <= 1.0e-12 {
        return None;
    }
    if tgt_rms > 1.0e-12 {
        Some(20.0 * (tgt_rms / pivot_rms).log10())
    } else {
        Some(-120.0)
    }
}

/// Evaluates the exact normalized block-quadratic audio residual of `wire`'s `z_head` surface
/// across `blocks` (`0.0` = exact reproduction of every block residual).
#[must_use]
pub fn eval_wire_z_head_block_loss(
    wire: &ControlBusAfarsV5Wire,
    tier_idx: usize,
    blocks: &[KroneckerAudioBlock],
) -> f64 {
    if blocks.is_empty() {
        return 0.0;
    }
    let zero_lfo = [0.0_f32; 8];
    let zero_env = [0.0_f32; 4];
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for blk in blocks {
        if !blk.weight.is_finite() || blk.weight <= 0.0 {
            continue;
        }
        let (_, z_f32) = eval_afars_wire_point_f32(
            wire,
            tier_idx,
            &blk.switch_opts,
            &blk.u_norm,
            &zero_lfo,
            &zero_env,
        );
        let z = z_f32.map(f64::from);
        // Quadratic residual: `e0 - 2 r^T z + z^T A z`.
        let mut r_dot = 0.0_f64;
        let mut z_a_z = 0.0_f64;
        for c in 0..AFARS_Z_HEAD_DIM {
            r_dot += blk.rhs[c] * z[c];
            let zc = z[c];
            for r in 0..c {
                z_a_z += 2.0 * z[r] * blk.gram_uplo[uplo_u_index(r, c)] * zc;
            }
            z_a_z += zc * blk.gram_uplo[uplo_u_index(c, c)] * zc;
        }
        let block_res = (blk.base_residual_energy - 2.0 * r_dot + z_a_z).max(0.0);
        num += blk.weight * block_res;
        den += blk.weight * blk.target_energy.max(1.0e-12);
    }
    if den > 1.0e-12 { num / den } else { 0.0 }
}

struct BlockAudioBuffers<'a> {
    h_l: &'a [f64],
    h_r: &'a [f64],
    res_l: &'a [f64],
    res_r: &'a [f64],
    tw_l: &'a [f64],
    tw_r: &'a [f64],
    total_n: usize,
    is_stereo: bool,
}

struct BlockPoseMeta {
    stem_index: u16,
    switch_opts: [u8; 16],
    u_norm: [f32; 16],
    weight: f64,
    rel_rms_db: Option<f64>,
}

struct OwnedBlockAudioBuffers {
    h_l: Vec<f64>,
    h_r: Vec<f64>,
    res_l: Vec<f64>,
    res_r: Vec<f64>,
    tw_l: Vec<f64>,
    tw_r: Vec<f64>,
    total_n: usize,
    is_stereo: bool,
}

impl OwnedBlockAudioBuffers {
    fn as_view(&self) -> BlockAudioBuffers<'_> {
        BlockAudioBuffers {
            h_l: &self.h_l,
            h_r: &self.h_r,
            res_l: &self.res_l,
            res_r: &self.res_r,
            tw_l: &self.tw_l,
            tw_r: &self.tw_r,
            total_n: self.total_n,
            is_stereo: self.is_stereo,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_projected_mode_buffers(
    phi: &SonaV5BasisMatrix,
    applied: &AppliedAfarsModelF64,
    base_l: &[f64],
    base_r: &[f64],
    target_l: &[f64],
    target_r: &[f64],
    zone: &DryGuideZoneWeights,
    erb: Option<&Erb36WhiteningFilter>,
    n: usize,
    z_start: usize,
    z_end: usize,
    is_stereo: bool,
) -> OwnedBlockAudioBuffers {
    let strip0 = &applied.model.strips[0];
    let s31_l = applied.eval_cfg.slot31_lr[0];
    let s31_r = applied.eval_cfg.slot31_lr[1];
    let mut h_l = vec![0.0_f64; AFARS_Z_HEAD_DIM * n];
    let mut h_r = vec![0.0_f64; AFARS_Z_HEAD_DIM * n];
    for k in 0..AFARS_Z_HEAD_DIM {
        let hl_k = &mut h_l[k * n..(k + 1) * n];
        let hr_k = &mut h_r[k * n..(k + 1) * n];
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            let wl = strip0.w_ro_head[k][0][f] * s31_l;
            let wr = strip0.w_ro_head[k][1][f] * s31_r;
            if wl == 0.0 && wr == 0.0 {
                continue;
            }
            let col_l = &phi.cols_l[f * phi.num_frames..f * phi.num_frames + n];
            let col_r = &phi.cols_r[f * phi.num_frames..f * phi.num_frames + n];
            for i in 0..n {
                hl_k[i] += wl * col_l[i];
                hr_k[i] += wr * col_r[i];
            }
        }
    }
    let mut res_l: Vec<f64> = (0..n).map(|i| target_l[i] - base_l[i]).collect();
    let mut res_r: Vec<f64> = (0..n).map(|i| target_r[i] - base_r[i]).collect();
    let mut tw_l = target_l[..n].to_vec();
    let mut tw_r = target_r[..n].to_vec();
    if let Some(ef) = erb.filter(|e| e.is_active) {
        let mut tmp_l = vec![0.0_f64; n];
        let mut tmp_r = vec![0.0_f64; n];
        ef.apply_pair(&res_l, &res_r, &mut tmp_l, &mut tmp_r);
        res_l.copy_from_slice(&tmp_l);
        res_r.copy_from_slice(&tmp_r);
        ef.apply_pair(&target_l[..n], &target_r[..n], &mut tw_l, &mut tw_r);
        for k in 0..AFARS_Z_HEAD_DIM {
            let hl_k = &mut h_l[k * n..(k + 1) * n];
            let hr_k = &mut h_r[k * n..(k + 1) * n];
            ef.apply_pair(hl_k, hr_k, &mut tmp_l, &mut tmp_r);
            hl_k.copy_from_slice(&tmp_l);
            hr_k.copy_from_slice(&tmp_r);
        }
    }
    for i in z_start..z_end.min(n) {
        let sw = zone.frame_weights[i].max(0.0).sqrt();
        res_l[i] *= sw;
        res_r[i] *= sw;
        tw_l[i] *= sw;
        tw_r[i] *= sw;
        for k in 0..AFARS_Z_HEAD_DIM {
            h_l[k * n + i] *= sw;
            h_r[k * n + i] *= sw;
        }
    }
    OwnedBlockAudioBuffers {
        h_l,
        h_r,
        res_l,
        res_r,
        tw_l,
        tw_r,
        total_n: n,
        is_stereo,
    }
}

fn blend_live_and_master_blocks(
    mut live_blk: KroneckerAudioBlock,
    m4_blk: &KroneckerAudioBlock,
) -> KroneckerAudioBlock {
    for (g, &gm) in live_blk.gram_uplo.iter_mut().zip(&m4_blk.gram_uplo) {
        *g = DUAL_LIVE_WEIGHT * *g + DUAL_MASTER_WEIGHT * gm;
    }
    for (r, &rm) in live_blk.rhs.iter_mut().zip(&m4_blk.rhs) {
        *r = DUAL_LIVE_WEIGHT * *r + DUAL_MASTER_WEIGHT * rm;
    }
    live_blk.base_residual_energy = DUAL_LIVE_WEIGHT * live_blk.base_residual_energy
        + DUAL_MASTER_WEIGHT * m4_blk.base_residual_energy;
    live_blk.target_energy = (DUAL_LIVE_WEIGHT * live_blk.target_energy
        + DUAL_MASTER_WEIGHT * m4_blk.target_energy)
        .max(1.0e-12);
    live_blk
}

/// Accumulates one `8 x 8` `uplo='U'` audio Gram block `A_b = H_b^T W_b H_b` and RHS
/// `r_b = H_b^T W_b (y_b - y_base_b)` over frame range `[start..end)`.
fn accumulate_single_audio_block(
    pose: &BlockPoseMeta,
    bufs: &BlockAudioBuffers<'_>,
    start: usize,
    end: usize,
) -> Option<KroneckerAudioBlock> {
    if end <= start || pose.weight <= 0.0 || !pose.weight.is_finite() {
        return None;
    }
    let mut gram_uplo = [0.0_f64; 36];
    let mut rhs = [0.0_f64; AFARS_Z_HEAD_DIM];
    let mut base_e = 0.0_f64;
    let mut tgt_e = 0.0_f64;
    for i in start..end {
        let rl = bufs.res_l[i];
        let tl = bufs.tw_l[i];
        base_e += rl * rl;
        tgt_e += tl * tl;
        if bufs.is_stereo {
            let rr = bufs.res_r[i];
            let tr = bufs.tw_r[i];
            base_e += rr * rr;
            tgt_e += tr * tr;
        }
    }
    let total_n = bufs.total_n;
    for c in 0..AFARS_Z_HEAD_DIM {
        let hc_l = &bufs.h_l[c * total_n + start..c * total_n + end];
        let hc_r = &bufs.h_r[c * total_n + start..c * total_n + end];
        let mut r_dot = 0.0_f64;
        for idx in 0..(end - start) {
            r_dot += hc_l[idx] * bufs.res_l[start + idx];
            if bufs.is_stereo {
                r_dot += hc_r[idx] * bufs.res_r[start + idx];
            }
        }
        rhs[c] = r_dot;
        for r in 0..=c {
            let hr_l = &bufs.h_l[r * total_n + start..r * total_n + end];
            let hr_r = &bufs.h_r[r * total_n + start..r * total_n + end];
            let mut dot = 0.0_f64;
            for idx in 0..(end - start) {
                dot += hr_l[idx] * hc_l[idx];
                if bufs.is_stereo {
                    dot += hr_r[idx] * hc_r[idx];
                }
            }
            gram_uplo[uplo_u_index(r, c)] = dot;
        }
    }
    Some(KroneckerAudioBlock {
        stem_index: pose.stem_index,
        switch_opts: pose.switch_opts,
        u_norm: pose.u_norm,
        gram_uplo,
        rhs,
        base_residual_energy: base_e,
        target_energy: tgt_e.max(1.0e-12),
        rel_rms_db: pose.rel_rms_db,
        weight: pose.weight,
    })
}

/// Extracts at most [`MAX_KRONECKER_BLOCKS`] (`384`, `< 180 KiB`) per-block `8 x 8` `Strip 0`
/// readout audio Grams `A_b` and residuals `r_b` across stationary stems and `64`-frame (`3 kHz`)
/// Mode-A sweep windows with nonlinear parameters latched from `wire` (`z_head == 0`).
pub fn extract_kronecker_audio_blocks(
    board_model: &SonaV5ModelF64,
    wire: &ControlBusAfarsV5Wire,
    stems: &[AfarsControlStem<'_>],
    _meta: &AfarsControlMeta,
    cfg: &KroneckerZHeadPolishConfig,
) -> Result<Vec<KroneckerAudioBlock>, TrainError> {
    let n_targets = usize::from(wire.hdr.num_targets).min(wire.target_ids.len());
    let mut target_kinds = Vec::with_capacity(n_targets);
    for i in 0..n_targets {
        let tid = AfarsTargetId(wire.target_ids[i].get());
        if let Some(kind) = tid.decode() {
            target_kinds.push(kind);
        }
    }

    let enabled: Vec<&AfarsControlStem<'_>> = stems
        .iter()
        .filter(|s| s.enabled && s.stem_weight.is_finite() && s.stem_weight > 0.0)
        .collect();
    if enabled.is_empty() {
        return Ok(Vec::new());
    }

    let pivot_stem = enabled
        .iter()
        .copied()
        .find(|s| s.is_reference_pivot)
        .unwrap_or(enabled[0]);
    let piv_n = pivot_stem.aligned_len();
    let piv_w = cfg.warmup_frames.min(piv_n / 4);
    let pivot_rms = stereo_rms(
        &pivot_stem.target_l[piv_w..piv_n],
        &pivot_stem.target_r[piv_w..piv_n],
        cfg.is_stereo,
    );
    let pivot_dry_rms = stereo_rms(
        &pivot_stem.dry_l[piv_w..piv_n],
        &pivot_stem.dry_r[piv_w..piv_n],
        cfg.is_stereo,
    );

    let zero_lfo = [0.0_f32; 8];
    let zero_env = [0.0_f32; 4];
    let zero_z = [0.0_f64; AFARS_Z_HEAD_DIM];
    let base_eval_cfg = SonaV5EvalConfig {
        tier: cfg.tier,
        sample_rate_hz: cfg.sample_rate_hz,
        oversample_factor: cfg.oversample_factor,
        ..SonaV5EvalConfig::default()
    };

    let mut blocks = Vec::new();
    for stem in enabled {
        let n = stem.aligned_len();
        let w_start = cfg.warmup_frames.min(n.saturating_sub(64));
        if n <= w_start + 32 {
            continue;
        }
        let sr = cfg.sample_rate_hz.max(44_100.0);
        let zone = DryGuideZoneWeights::build(
            &stem.dry_l[..n],
            &stem.dry_r[..n],
            &stem.target_l[..n],
            &stem.target_r[..n],
            w_start,
            sr,
        );
        let erb = Erb36WhiteningFilter::build(
            &stem.target_l[w_start..n],
            &stem.target_r[w_start..n],
            None,
            1.0,
            sr,
        )
        .ok();

        // Determine per-pose slices: Mode-A sweep windows (partitioned into `64`-frame blocks) or
        // stationary stem (single pose across `[w_start..n)`).
        type PoseSlice = (usize, usize, [u8; 16], [f32; 16], f64);
        let poses: Vec<PoseSlice> = if !stem.sweep_windows.is_empty() {
            stem.sweep_windows
                .iter()
                .filter_map(|win| {
                    let s0 = win.start_frame.max(w_start).min(n);
                    let s1 = win.end_frame.min(n);
                    (s1 > s0 + 8 && win.weight > 0.0).then_some((
                        s0,
                        s1,
                        win.switch_opts,
                        win.u_norm,
                        stem.stem_weight * win.weight,
                    ))
                })
                .collect()
        } else {
            vec![(w_start, n, stem.switch_opts, stem.u_norm, stem.stem_weight)]
        };

        for (p_start, p_end, sw_opts, u_norm, p_weight) in poses {
            let pose_dry_rms = stereo_rms(
                &stem.dry_l[p_start..p_end],
                &stem.dry_r[p_start..p_end],
                cfg.is_stereo,
            );
            if !stem.sweep_windows.is_empty() && pose_dry_rms < SILENT_DRY_POSE_RMS_THRESHOLD {
                continue;
            }
            let (theta_f32, _) = eval_afars_wire_point_f32(
                wire,
                cfg.tier.index(),
                &sw_opts,
                &u_norm,
                &zero_lfo,
                &zero_env,
            );
            let theta_f64: Vec<f64> = theta_f32[..target_kinds.len()]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let applied = apply_afars_targets_to_model_f64(
                board_model,
                &base_eval_cfg,
                &target_kinds,
                &theta_f64,
                &zero_z,
            );
            let fwd = eval_v5_model_forward(
                &applied.model,
                &stem.dry_l[..n],
                &stem.dry_r[..n],
                &applied.eval_cfg,
            )?;
            let phi_raw = extract_v5_basis_matrix_1x(
                &applied.model,
                &stem.dry_l[..n],
                &stem.dry_r[..n],
                &applied.eval_cfg,
            )?;
            let phi = filter_basis_by_t_reflections(&phi_raw, &applied.model, &applied.eval_cfg);

            // Project 28-feature `Strip 0` readout basis onto `w_ro_head[0..8]` in `Live 2x`, and
            // stack `0.15 * Live 2x + 0.85 * Master 4x` when `oversample_factor >= 2` and
            // `sr <= 100 kHz` so Kronecker polish preserves `REQ-5.5` dual-mode parity.
            let live_owned = build_projected_mode_buffers(
                &phi,
                &applied,
                &fwd.out_l,
                &fwd.out_r,
                &stem.target_l[..n],
                &stem.target_r[..n],
                &zone,
                erb.as_ref(),
                n,
                p_start,
                p_end,
                cfg.is_stereo,
            );
            let delta_pdc = SONA_V5_MASTER_4X_PDC.saturating_sub(CORE_PDC_LIVE_2X);
            let can_stack_m4 = applied.eval_cfg.oversample_factor >= 2
                && applied.eval_cfg.sample_rate_hz <= 100_000.0
                && n > w_start + delta_pdc + 64
                && !has_active_post_nl_for_m4_stack(&applied.model, &applied.eval_cfg);
            let m4_owned = if can_stack_m4
                && let Ok(phi_m4_raw) = extract_v5_basis_matrix_master4x(
                    &applied.model,
                    &stem.dry_l[..n],
                    &stem.dry_r[..n],
                    &applied.eval_cfg,
                ) {
                let phi_m4 =
                    filter_basis_by_t_reflections(&phi_m4_raw, &applied.model, &applied.eval_cfg);
                let (mut bl_m4, mut br_m4) = phi_m4.contract_model_readout(&applied.model);
                let s31 = applied.eval_cfg.slot31_lr;
                for i in 0..n {
                    bl_m4[i] *= s31[0];
                    br_m4[i] *= s31[1];
                }
                if (applied.model.header_flags & DNBN_FLAG_STEREO_OUT) == 0 {
                    for i in 0..n {
                        let avg = 0.5 * (bl_m4[i] + br_m4[i]);
                        bl_m4[i] = avg;
                        br_m4[i] = avg;
                    }
                }
                let mut tl_sh = vec![0.0_f64; n];
                let mut tr_sh = vec![0.0_f64; n];
                tl_sh[delta_pdc..n].copy_from_slice(&stem.target_l[..n - delta_pdc]);
                tr_sh[delta_pdc..n].copy_from_slice(&stem.target_r[..n - delta_pdc]);
                let mut dl_sh = vec![0.0_f64; n];
                let mut dr_sh = vec![0.0_f64; n];
                dl_sh[delta_pdc..n].copy_from_slice(&stem.dry_l[..n - delta_pdc]);
                dr_sh[delta_pdc..n].copy_from_slice(&stem.dry_r[..n - delta_pdc]);
                let w_m4 = w_start + delta_pdc;
                let zone_m4 = DryGuideZoneWeights::build(&dl_sh, &dr_sh, &tl_sh, &tr_sh, w_m4, sr);
                let erb_m4 =
                    Erb36WhiteningFilter::build(&tl_sh[w_m4..n], &tr_sh[w_m4..n], None, 1.0, sr)
                        .ok();
                let m4_s = (p_start + delta_pdc).min(n);
                let m4_e = (p_end + delta_pdc).min(n);
                Some(build_projected_mode_buffers(
                    &phi_m4,
                    &applied,
                    &bl_m4,
                    &br_m4,
                    &tl_sh,
                    &tr_sh,
                    &zone_m4,
                    erb_m4.as_ref(),
                    n,
                    m4_s,
                    m4_e,
                    cfg.is_stereo,
                ))
            } else {
                None
            };

            let pose_rms = stereo_rms(
                &stem.target_l[p_start..p_end],
                &stem.target_r[p_start..p_end],
                cfg.is_stereo,
            );
            let ref_rms = if !stem.sweep_windows.is_empty() && pivot_dry_rms > 1.0e-12 {
                pivot_rms * (pose_dry_rms / pivot_dry_rms)
            } else {
                pivot_rms
            };
            let rdb = rel_db(pose_rms, ref_rms);

            let pose_meta = BlockPoseMeta {
                stem_index: stem.stem_index,
                switch_opts: sw_opts,
                u_norm,
                weight: p_weight,
                rel_rms_db: rdb,
            };
            let live_view = live_owned.as_view();
            let m4_view = m4_owned.as_ref().map(OwnedBlockAudioBuffers::as_view);

            let push_blended = |blocks: &mut Vec<KroneckerAudioBlock>, s: usize, e: usize| {
                let Some(live_blk) = accumulate_single_audio_block(&pose_meta, &live_view, s, e)
                else {
                    return;
                };
                if let Some(ref mv) = m4_view {
                    let ms = (s + delta_pdc).min(n);
                    let me = (e + delta_pdc).min(n);
                    if me > ms + 8
                        && let Some(m4_blk) = accumulate_single_audio_block(&pose_meta, mv, ms, me)
                    {
                        blocks.push(blend_live_and_master_blocks(live_blk, &m4_blk));
                        return;
                    }
                }
                blocks.push(live_blk);
            };

            if !stem.sweep_windows.is_empty() {
                // Subdivide sweep window into `64`-frame (`3 kHz`) blocks.
                let mut cur = p_start;
                while cur < p_end {
                    let nxt = (cur + KRONECKER_SWEEP_BLOCK_FRAMES).min(p_end);
                    push_blended(&mut blocks, cur, nxt);
                    cur = nxt;
                }
            } else {
                push_blended(&mut blocks, p_start, p_end);
            }
        }
    }

    // Deterministically thin blocks if exceeding `MAX_KRONECKER_BLOCKS` (`< 180 KiB` guarantee).
    if blocks.len() > MAX_KRONECKER_BLOCKS {
        let total = blocks.len();
        let mut thinned = Vec::with_capacity(MAX_KRONECKER_BLOCKS);
        for i in 0..MAX_KRONECKER_BLOCKS {
            let src_idx = (i * total) / MAX_KRONECKER_BLOCKS;
            thinned.push(blocks[src_idx].clone());
        }
        blocks = thinned;
    }
    Ok(blocks)
}

/// Returns `true` when `wire` routes a scalar gain target (`Slot31` or `StripLog2Gain { strip: 0 }`).
#[must_use]
pub(super) fn wire_has_scalar_gain_target(wire: &ControlBusAfarsV5Wire) -> bool {
    let n_targets = usize::from(wire.hdr.num_targets).min(wire.target_ids.len());
    (0..n_targets).any(|i| {
        matches!(
            AfarsTargetId(wire.target_ids[i].get()).decode(),
            Some(AfarsTargetKind::Slot31 { .. } | AfarsTargetKind::StripLog2Gain { strip: 0 })
        )
    })
}

/// Returns `true` when `Strip 0` Head `0` is aligned (`cos >= 0.99`) with `w_ro_lr` (`PiSSA-DoRA`).
#[must_use]
pub(super) fn is_strip0_head0_aligned_with_base(model: &SonaV5ModelF64) -> bool {
    let strip0 = &model.strips[0];
    let mut dot = 0.0_f64;
    let mut nb = 0.0_f64;
    let mut nh = 0.0_f64;
    for ch in 0..2 {
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            let b = strip0.w_ro_lr[ch][f];
            let h = strip0.w_ro_head[0][ch][f];
            dot += b * h;
            nb += b * b;
            nh += h * h;
        }
    }
    nb > 1.0e-12 && nh > 1.0e-12 && (dot / (nb * nh).sqrt()) >= 0.99
}

#[cfg(test)]
mod tests {
    use dnam_vm::Tier;
    use dnam_vm::bin::{AfarsTargetId, AfarsTargetKind};
    use zerocopy::byteorder::little_endian::U16;

    use super::super::super::super::ro_head_svd::seed_strip_w_ro_head_orthogonal_fallback;
    use super::super::super::super::stem::SweepWindowSlice;
    use super::super::polish_afars_z_head_kronecker_from_stems;
    use super::*;

    #[test]
    fn test_extract_kronecker_audio_blocks_from_stationary_and_sweep_stems_improves_audio_fit() {
        let sr = 48_000.0;
        let n = 640_usize;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.35 * (core::f64::consts::TAU * 260.0 * t).sin()
                    + 0.20 * (core::f64::consts::TAU * 1_240.0 * t).cos()
            })
            .collect();

        let mut model = SonaV5ModelF64::new(sr);
        crate::solver::booster::set_strip_unity_passthrough(&mut model.strips[0]);
        // Distinct filter cutoffs across L_2 / L_4 / L_5 + active drive make readout heads non-collinear.
        model.strips[0].stages_l[2].log2_fc_hz = [
            180.0_f64.log2(),
            420.0_f64.log2(),
            950.0_f64.log2(),
            2_400.0_f64.log2(),
        ];
        model.strips[0].stages_l[4].log2_fc_hz = [
            300.0_f64.log2(),
            780.0_f64.log2(),
            1_900.0_f64.log2(),
            4_800.0_f64.log2(),
        ];
        model.strips[0].stages_l[5].log2_fc_hz = [
            520.0_f64.log2(),
            1_350.0_f64.log2(),
            3_200.0_f64.log2(),
            7_500.0_f64.log2(),
        ];
        model.strips[0].stages_s[0].drive = [2.2, 1.8, 2.5, 1.6];
        model.strips[0].w_ro_lr[0][16] = 0.5;
        model.strips[0].w_ro_lr[1][16] = 0.5;
        seed_strip_w_ro_head_orthogonal_fallback(&mut model.strips[0]);
        model.strips[0].w_ro_head[0] = model.strips[0].w_ro_lr;

        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        let y_piv = eval_v5_model_forward(&model, &dry, &dry, &eval_cfg).unwrap();

        // Off-pivot target with true `z_head[1] = 0.85` readout displacement at `u0 = +1.0`.
        let mut off_m = model.clone();
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            off_m.strips[0].w_ro_lr[0][f] += 0.85 * model.strips[0].w_ro_head[1][0][f];
            off_m.strips[0].w_ro_lr[1][f] += 0.85 * model.strips[0].w_ro_head[1][1][f];
        }
        let y_off = eval_v5_model_forward(&off_m, &dry, &dry, &eval_cfg).unwrap();

        let meta = AfarsControlMeta {
            num_controls: 1,
            ..AfarsControlMeta::default()
        };
        let mut wire = ControlBusAfarsV5Wire::active_empty();
        wire.hdr.num_targets = 1;
        wire.target_ids[0] = U16::new(
            AfarsTargetId::encode(AfarsTargetKind::StripLog2Gain { strip: 0 })
                .unwrap()
                .0,
        );
        wire.recompute_tier_target_ends().unwrap();
        wire.hdr.num_curves_1d = 1;
        wire.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
            0,
            &[-1.0, 0.0, 1.0],
            1,
            &[1.0, 1.0],
            None,
            0,
            0,
        )
        .unwrap();

        let mut u_hi = [0.0_f32; 16];
        u_hi[0] = 1.0;
        let wins = [SweepWindowSlice {
            start_frame: 128,
            end_frame: 512,
            switch_opts: [0; 16],
            u_norm: u_hi,
            weight: 1.0,
        }];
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
                target_l: &y_piv.out_l,
                target_r: &y_piv.out_r,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 1,
                is_reference_pivot: false,
                is_sweep: true,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: u_hi,
                dry_l: &dry,
                dry_r: &dry,
                target_l: &y_off.out_l,
                target_r: &y_off.out_r,
                sweep_windows: &wins,
                freeze_hold_window: None,
            },
        ];

        let cfg = KroneckerZHeadPolishConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            warmup_frames: 128,
            is_stereo: false,
            pcg_sweeps: 5,
            enable_radial_gate: true,
            ..KroneckerZHeadPolishConfig::default()
        };
        let rep = polish_afars_z_head_kronecker_from_stems(&model, &mut wire, &stems, &meta, &cfg)
            .unwrap();
        assert!(rep.accepted);
        assert!(
            rep.num_blocks >= 7,
            "1 stationary + 6x64-frame sweep blocks"
        );
        assert!(rep.uatt_after < 0.05 * rep.uatt_before);
        let (_, z_hi) = eval_afars_wire_point_f32(&wire, 0, &[0; 16], &u_hi, &[0.0; 8], &[0.0; 4]);
        assert!((z_hi[1] - 0.85).abs() < 0.08, "z_hi[1]={}", z_hi[1]);

        // Silent dry-gap sweep windows must be skipped and low-level active sweep bursts (`-30 dBFS`)
        // at unity device gain must keep `rel_rms_db` near `0 dB` so Head 0 remains locked.
        let mut dry_quiet = dry.clone();
        for x in &mut dry_quiet[128..320] {
            *x = 0.0;
        }
        for x in &mut dry_quiet[320..512] {
            *x *= 0.03;
        }
        let y_quiet = eval_v5_model_forward(&model, &dry_quiet, &dry_quiet, &eval_cfg).unwrap();
        let q_wins = [
            SweepWindowSlice {
                start_frame: 128,
                end_frame: 320,
                switch_opts: [0; 16],
                u_norm: u_hi,
                weight: 1.0,
            },
            SweepWindowSlice {
                start_frame: 320,
                end_frame: 512,
                switch_opts: [0; 16],
                u_norm: u_hi,
                weight: 1.0,
            },
        ];
        let stems_q = [
            stems[0],
            AfarsControlStem {
                dry_l: &dry_quiet,
                dry_r: &dry_quiet,
                target_l: &y_quiet.out_l,
                target_r: &y_quiet.out_r,
                sweep_windows: &q_wins,
                ..stems[1]
            },
        ];
        let q_blks = extract_kronecker_audio_blocks(&model, &wire, &stems_q, &meta, &cfg).unwrap();
        assert_eq!(q_blks.len(), 4, "1 stationary + 3x64 active quiet blocks");
        for blk in &q_blks[1..] {
            assert!(
                blk.rel_rms_db.is_some_and(|db| db > -2.0),
                "quiet unity burst must stay near 0 dB rel_rms_db, got {:?}",
                blk.rel_rms_db
            );
        }
    }
}
