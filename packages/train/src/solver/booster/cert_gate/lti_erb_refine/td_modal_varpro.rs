//! Multi-band log-ERB Kautz pole seeding for upper-tier residual strips and exact causal
//! time-domain (`Live 2x` + `Master 4x`) `[L_4 -> M_4 -> L_5]` modal readout `VarPro` projection
//! (`ADR-0030`, `REQ-5.5`, `REQ-5.6`, `ref[dsp.op-m.kautz.coupled-form]`,
//! `ref[train.pipeline.nested-varpro-schur]`).

use core::f64::consts::PI;

use dnam_kernels::{
    SONA_V5_FEATURES_PER_STRIP, SONA_V5_L4_READOUT_OFFSET, SONA_V5_L5_READOUT_OFFSET,
    SONA_V5_MASTER_4X_PDC,
};
use dnam_vm::Tier;
use dnam_vm::bin::{DNBN_FLAG_STEREO_OUT, STRIP_POST_S3_MODAL_BIQUADS};

use crate::error::TrainError;
use crate::linalg::cholesky::solve_uplo_u_cholesky_2ch;
use crate::perceptual::erblet::erb_to_hz;
use crate::solver::eval::{CORE_PDC_LIVE_2X, eval_v5_model_forward};
use crate::solver::model::{SonaV5ModelF64, SonaV5StripF64};
use crate::solver::pooled::op_t_quad::is_op_t_quad_active;
use crate::solver::varpro::{
    SonaV5BasisMatrix, extract_v5_basis_matrix_1x, extract_v5_basis_matrix_master4x,
    filter_basis_by_t_reflections, strip_basis_col_offset,
};
use crate::solver::vector_fit::{RelocatedModalPole, hz_to_erb};
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::super::super::wire_snap::{
    enforce_lower_tier_lock, set_strip_unity_passthrough, snap_tier_to_exact_wire,
    tier_new_strip_range,
};
use super::super::AcousticTierSelectionCtx;
use super::eval_vm_master4x_ir;
use super::td_refl_polish::tier_acoustic_master_weight;

/// Number of linearly independent `[L_4 -> M_4 -> L_5]` modal readout degrees of freedom per
/// pure-LTI strip (`8` `L_4 [LP, BP]` + `8` `L_5 [LP, BP]` + `1` tied 4-lane `HP_5` direct tap).
const MODAL_STRIP_INDEP_COLS: usize = 17;

/// Builds `8` log-ERB-spaced overlapping Kautz poles spanning `[45 Hz, min(17.2 kHz, 0.36 * sr)]`
/// for broadband residual strip `sub_idx` (`0..sub_count`) on `Pro` (`Strip 3`) and `Ultra`
/// (`Strips 5..8`), ensuring uniform psychoacoustic coverage across mid/high ERB bands.
pub(super) fn build_broadband_erb_kautz_poles(
    sample_rate_hz: f64,
    core_sr_hz: f64,
    sub_idx: usize,
    sub_count: usize,
) -> Vec<RelocatedModalPole> {
    let sr = sample_rate_hz.max(44_100.0);
    let f_lo = 45.0_f64;
    let f_hi = 17_200.0_f64.min(0.36 * sr).max(1_000.0);
    let erb_lo = hz_to_erb(f_lo);
    let erb_hi = hz_to_erb(f_hi);
    let total_poles = (sub_count.max(1) * STRIP_POST_S3_MODAL_BIQUADS).max(1);
    let k_damp = if sub_count >= 3 { 0.40 } else { 0.52 };

    (0..STRIP_POST_S3_MODAL_BIQUADS)
        .map(|local_j| {
            // Interleave across strips so `L_4[l]` and `L_5[l]` in each lane sit well apart in Hz.
            let global_j = local_j * sub_count.max(1) + sub_idx.min(sub_count.saturating_sub(1));
            let frac = if total_poles > 1 {
                (global_j as f64) / ((total_poles - 1) as f64)
            } else {
                0.5
            };
            let fc = erb_to_hz(erb_lo + frac * (erb_hi - erb_lo)).clamp(20.0, 0.46 * core_sr_hz);
            RelocatedModalPole {
                g: (PI * fc / core_sr_hz).tan(),
                log2_fc_hz: fc.log2(),
                k: k_damp,
            }
        })
        .collect()
}

/// Initializes `strip`'s `[L_4 -> M_4 -> L_5]` unitary all-pass cascade from `poles[0..8]` with
/// zero initial readout weights, ready for joint causal time-domain `VarPro` projection.
pub(super) fn init_strip_l45_poles_zero_readout(
    strip: &mut SonaV5StripF64,
    poles: &[RelocatedModalPole],
) {
    set_strip_unity_passthrough(strip);
    for l in 0..4 {
        if let Some(p4) = poles.get(l) {
            strip.stages_l[4].log2_fc_hz[l] = p4.log2_fc_hz;
            strip.stages_l[4].k[l] = p4.k;
            strip.stages_l[4].c_u[l] = 1.0;
            strip.stages_l[4].c_lp[l] = 0.0;
            strip.stages_l[4].c_bp[l] = -2.0 * p4.k;
        }
        if let Some(p5) = poles.get(4 + l) {
            strip.stages_l[5].log2_fc_hz[l] = p5.log2_fc_hz;
            strip.stages_l[5].k[l] = p5.k;
        }
    }
    strip.post_s3_b_modal = [1.0; STRIP_POST_S3_MODAL_BIQUADS];
    strip.w_ro_lr = [[0.0; SONA_V5_FEATURES_PER_STRIP]; 2];
}

/// Compresses `phi`'s `20` post-`S_3` columns per strip in `strip_range` into `17` linearly
/// independent columns (`8` `L_4 [LP, BP]` + `8` `L_5 [LP, BP]` + `1` summed 4-lane `HP_5` column).
fn extract_reduced_modal_basis(
    phi: &SonaV5BasisMatrix,
    strip_range: &core::ops::Range<usize>,
    tier: Tier,
) -> SonaV5BasisMatrix {
    let n = phi.num_frames;
    let n_strips = strip_range.len();
    let red_dim = n_strips * MODAL_STRIP_INDEP_COLS;
    let mut cols_l = vec![0.0_f64; red_dim * n];
    let mut cols_r = vec![0.0_f64; red_dim * n];

    for (si, s_idx) in strip_range.clone().enumerate() {
        let src_base = strip_basis_col_offset(s_idx);
        let dst_base = si * MODAL_STRIP_INDEP_COLS;
        for f in 0..16 {
            let src_col = src_base + SONA_V5_L4_READOUT_OFFSET + f;
            let dst_col = dst_base + f;
            cols_l[dst_col * n..(dst_col + 1) * n].copy_from_slice(phi.col_l(src_col));
            cols_r[dst_col * n..(dst_col + 1) * n].copy_from_slice(phi.col_r(src_col));
        }
        // Column 16 sums the 4 identical `HP_5` lanes (`w_hp5[0..4] = 0.25 * g_0`).
        let hp_dst = dst_base + 16;
        for lane in 0..4 {
            let src_col = src_base + SONA_V5_L5_READOUT_OFFSET + 8 + lane;
            let sl = phi.col_l(src_col);
            let sr = phi.col_r(src_col);
            let dl = &mut cols_l[hp_dst * n..(hp_dst + 1) * n];
            let dr = &mut cols_r[hp_dst * n..(hp_dst + 1) * n];
            for i in 0..n {
                dl[i] += 0.25 * sl[i];
                dr[i] += 0.25 * sr[i];
            }
        }
    }

    SonaV5BasisMatrix {
        dim: red_dim,
        num_frames: n,
        tier,
        mono_4lane: phi.mono_4lane,
        pss_period_frames: None,
        cols_l,
        cols_r,
    }
}

/// Projects the newly unlocked tier strips' `[L_4 -> M_4 -> L_5]` modal readouts (`17` independent
/// columns per strip, keeping `L_2` columns `0..8` strictly zero) in exact causal time domain
/// across `Live 2x` and `Master 4x` against `target - y_locked` (`0-ULP` lower-tier invariance).
pub(super) fn solve_tier_l45_modal_readouts_time_domain(
    cand: &mut SonaV5ModelF64,
    ctx: &AcousticTierSelectionCtx<'_>,
) -> Result<(), TrainError> {
    let n_quads = SonaV5ModelF64::tier_transport_quad_count(ctx.tier);
    if cand.pooled_q.post_mix > 1.0e-6
        || cand.transport_quads[..n_quads]
            .iter()
            .any(is_op_t_quad_active)
    {
        return Ok(());
    }
    let strip_range = tier_new_strip_range(ctx.tier);
    if strip_range.is_empty() {
        return Ok(());
    }
    let sr = ctx.cfg.sample_rate_hz.max(44_100.0);
    let n = ctx.train_pairs.aligned_len();
    let warmup = ctx.cfg.warmup_frames.min(n / 4);
    if n <= warmup + 256 {
        return Ok(());
    }

    // Snap pole parameters (`f32`) and zero new strips' readouts to measure exact baseline output.
    enforce_lower_tier_lock(cand, ctx.cur_model, ctx.tier);
    for s_idx in strip_range.clone() {
        cand.strips[s_idx].w_ro_lr = [[0.0; SONA_V5_FEATURES_PER_STRIP]; 2];
    }
    snap_tier_to_exact_wire(cand, ctx.tier)?;

    let in_l = &ctx.train_pairs.in_l[..n];
    let in_r = &ctx.train_pairs.in_r[..n];
    let tl = &ctx.train_pairs.target_l[..n];
    let tr = &ctx.train_pairs.target_r[..n];

    let base_live = eval_v5_model_forward(cand, in_l, in_r, &ctx.eval_tier_cfg)?;
    let phi_live_full = extract_v5_basis_matrix_1x(cand, in_l, in_r, &ctx.eval_tier_cfg)?;
    let red_live = extract_reduced_modal_basis(&phi_live_full, &strip_range, ctx.tier);
    let psi_live = filter_basis_by_t_reflections(&red_live, cand, &ctx.eval_tier_cfg);

    let m4_bundle = if ctx.cfg.oversample_factor >= 2 && sr <= 100_000.0 {
        let dpdc_nom = SONA_V5_MASTER_4X_PDC.saturating_sub(CORE_PDC_LIVE_2X);
        if n > warmup + dpdc_nom + 128 {
            if let Some((bl4, br4, pdc4)) = eval_vm_master4x_ir(cand, ctx.tier, sr, in_l, in_r)
                && pdc4 >= CORE_PDC_LIVE_2X
            {
                let dpdc = pdc4 - CORE_PDC_LIVE_2X;
                let phi_m4_full =
                    extract_v5_basis_matrix_master4x(cand, in_l, in_r, &ctx.eval_tier_cfg)?;
                let red_m4 = extract_reduced_modal_basis(&phi_m4_full, &strip_range, ctx.tier);
                let psi_m4 = filter_basis_by_t_reflections(&red_m4, cand, &ctx.eval_tier_cfg);
                (n > warmup + dpdc + 128).then_some((bl4, br4, psi_m4, dpdc))
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let (w_live, w_m4) = if m4_bundle.is_some() {
        let wm = tier_acoustic_master_weight(ctx.tier);
        (1.0 - wm, wm)
    } else {
        (1.0, 0.0)
    };

    let dim = psi_live.dim;
    let mono_out = (cand.header_flags & DNBN_FLAG_STEREO_OUT) == 0;
    let mut gram_l = vec![0.0_f64; uplo_u_packed_len(dim)];
    let mut gram_r = vec![0.0_f64; uplo_u_packed_len(dim)];
    let mut rhs_l = vec![[0.0_f64; 2]; dim];
    let mut rhs_r = vec![[0.0_f64; 2]; dim];

    let mut res_live_l = vec![0.0_f64; n];
    let mut res_live_r = vec![0.0_f64; n];
    for i in warmup..n {
        res_live_l[i] = tl[i] - base_live.out_l[i];
        res_live_r[i] = tr[i] - base_live.out_r[i];
    }
    let (res_m4_l, res_m4_r) = if let Some((ref bl4, ref br4, _, dpdc)) = m4_bundle {
        let mut rl = vec![0.0_f64; n];
        let mut rr = vec![0.0_f64; n];
        for i in warmup..(n - dpdc) {
            rl[dpdc + i] = tl[i] - bl4[dpdc + i];
            rr[dpdc + i] = tr[i] - br4[dpdc + i];
        }
        (rl, rr)
    } else {
        (Vec::new(), Vec::new())
    };

    for c in 0..dim {
        let cl_live = psi_live.col_l(c);
        let cr_live = psi_live.col_r(c);
        let mut bl = 0.0_f64;
        let mut br = 0.0_f64;
        for i in warmup..n {
            bl += w_live * cl_live[i] * res_live_l[i];
            br += w_live * cr_live[i] * res_live_r[i];
        }
        if let Some((_, _, ref psi_m4, dpdc)) = m4_bundle {
            let cl4 = psi_m4.col_l(c);
            let cr4 = psi_m4.col_r(c);
            for i in (warmup + dpdc)..n {
                bl += w_m4 * cl4[i] * res_m4_l[i];
                br += w_m4 * cr4[i] * res_m4_r[i];
            }
        }
        rhs_l[c][0] = bl;
        rhs_r[c][0] = br;

        let col_off = uplo_u_index(0, c);
        for r in 0..=c {
            let rl_live = psi_live.col_l(r);
            let rr_live = psi_live.col_r(r);
            let mut gl = 0.0_f64;
            let mut gr = 0.0_f64;
            for i in warmup..n {
                gl += w_live * rl_live[i] * cl_live[i];
                gr += w_live * rr_live[i] * cr_live[i];
            }
            if let Some((_, _, ref psi_m4, dpdc)) = m4_bundle {
                let rl4 = psi_m4.col_l(r);
                let rr4 = psi_m4.col_r(r);
                let cl4 = psi_m4.col_l(c);
                let cr4 = psi_m4.col_r(c);
                for i in (warmup + dpdc)..n {
                    gl += w_m4 * rl4[i] * cl4[i];
                    gr += w_m4 * rr4[i] * cr4[i];
                }
            }
            gram_l[col_off + r] = gl;
            gram_r[col_off + r] = gr;
        }
    }

    let ridge_rel = ctx.cfg.ridge_rel.max(1.0e-6);
    let (sol_l, sol_r) = if mono_out {
        for idx in 0..gram_l.len() {
            gram_l[idx] = 0.5 * (gram_l[idx] + gram_r[idx]);
        }
        for c in 0..dim {
            rhs_l[c][0] = 0.5 * (rhs_l[c][0] + rhs_r[c][0]);
        }
        let dmax = (0..dim)
            .map(|c| gram_l[uplo_u_index(c, c)])
            .fold(0.0_f64, f64::max);
        let s = solve_uplo_u_cholesky_2ch(&gram_l, &rhs_l, (dmax * ridge_rel).max(1.0e-12))?;
        (s.clone(), s)
    } else {
        let dl = (0..dim)
            .map(|c| gram_l[uplo_u_index(c, c)])
            .fold(0.0_f64, f64::max);
        let dr = (0..dim)
            .map(|c| gram_r[uplo_u_index(c, c)])
            .fold(0.0_f64, f64::max);
        let sl = solve_uplo_u_cholesky_2ch(&gram_l, &rhs_l, (dl * ridge_rel).max(1.0e-12))?;
        let sr_v = solve_uplo_u_cholesky_2ch(&gram_r, &rhs_r, (dr * ridge_rel).max(1.0e-12))?;
        (sl, sr_v)
    };

    for (si, s_idx) in strip_range.enumerate() {
        let base = si * MODAL_STRIP_INDEP_COLS;
        let st = &mut cand.strips[s_idx];
        st.w_ro_lr = [[0.0; SONA_V5_FEATURES_PER_STRIP]; 2];
        for f in 0..16 {
            st.w_ro_lr[0][SONA_V5_L4_READOUT_OFFSET + f] = sol_l[base + f][0].clamp(-64.0, 64.0);
            st.w_ro_lr[1][SONA_V5_L4_READOUT_OFFSET + f] = sol_r[base + f][0].clamp(-64.0, 64.0);
        }
        let g_hp_l = (0.25 * sol_l[base + 16][0]).clamp(-64.0, 64.0);
        let g_hp_r = (0.25 * sol_r[base + 16][0]).clamp(-64.0, 64.0);
        for lane in 0..4 {
            st.w_ro_lr[0][SONA_V5_L5_READOUT_OFFSET + 8 + lane] = g_hp_l;
            st.w_ro_lr[1][SONA_V5_L5_READOUT_OFFSET + 8 + lane] = g_hp_r;
        }
    }
    Ok(())
}
