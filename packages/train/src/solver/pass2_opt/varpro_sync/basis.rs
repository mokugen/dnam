//! Linear basis column builders and `uplo='U'` Ozaki-Cholesky solve helpers for
//! [`super::varpro_sync`].

use crate::control::clamp::{MAX_GAIN_IDEMPOTENT, evaluate_readout_spectral_magnitudes};
use crate::error::TrainError;
use crate::linalg::cholesky::solve_uplo_adaptive_ridge;
use crate::linalg::varpro::assemble_ozaki_normal_equations;
use crate::runner::{ActiveComputeBackend, TrainRunner};
use crate::wide_gram::uplo_u_index;

const VARPRO_MAX_READOUT_ABS: f64 = 7.5;
const VARPRO_MAX_READOUT_L1_NORM: f64 = 48.0;
const _: () = assert!(
    VARPRO_MAX_READOUT_ABS > 0.0
        && VARPRO_MAX_READOUT_ABS < 8.0
        && VARPRO_MAX_READOUT_L1_NORM > 0.0
        && VARPRO_MAX_READOUT_L1_NORM < 100.0
);

use super::super::super::model::cascade::sanitize_unit_f64;
use super::super::super::model::{SonaModelF64, TierReadoutPrefixF64};
use super::super::adjoints::{KautzChannelStepper, kautz_host_onset_delay};

#[derive(Clone, Debug)]
pub(super) struct ChannelReadoutSol {
    pub direct_s2_u: f64,
    pub direct_s2_hp: f64,
    pub w_ro_6_to_11: Vec<[f64; 3]>,
    pub fir: Vec<f64>,
    pub kautz_indices: Vec<usize>,
    pub kautz_c_re: Vec<f64>,
    pub kautz_c_im: Vec<f64>,
}

fn snapshot_prefix_from_model(model: &SonaModelF64) -> TierReadoutPrefixF64 {
    let mut ovr = TierReadoutPrefixF64 {
        pre_conv_u_gain: model.pre_conv_u_gain,
        pre_conv_hp_gain: model.pre_conv_hp_gain,
        direct_s2_u_gain: model.direct_s2_u_gain,
        direct_s2_hp_gain: model.direct_s2_hp_gain,
        w_ro: model.w_ro,
        fir_l: model.fir_l,
        fir_r: model.fir_r,
        ..TierReadoutPrefixF64::default()
    };
    for (k, kp) in model.kautz.iter().enumerate() {
        ovr.kautz_b_gamma[k] = kp.b_gamma;
        ovr.kautz_c_re_l[k] = kp.c_re_l;
        ovr.kautz_c_im_l[k] = kp.c_im_l;
        ovr.kautz_c_re_r[k] = kp.c_re_r;
        ovr.kautz_c_im_r[k] = kp.c_im_r;
    }
    ovr
}

#[inline]
fn blend_readout(old: f64, new: f64, alpha: f64) -> f64 {
    if alpha >= 1.0 {
        new
    } else {
        old + alpha * (new - old)
    }
}

#[inline]
pub(in crate::solver::pass2_opt) fn project_direct_s2_within_6db(
    direct_u: &mut f64,
    direct_hp: &mut f64,
    ro_pole_48k: f64,
    sample_rate_hz: f64,
) -> bool {
    if !direct_u.is_finite() || !direct_hp.is_finite() {
        *direct_u = 0.0;
        *direct_hp = 0.0;
        return true;
    }
    let mags = evaluate_readout_spectral_magnitudes(
        &[*direct_u, *direct_hp],
        ro_pole_48k,
        sample_rate_hz,
        32,
    );
    if mags.iter().any(|m| !m.is_finite()) {
        *direct_u = 0.0;
        *direct_hp = 0.0;
        return true;
    }
    let peak = mags.iter().copied().fold(0.0_f64, f64::max);
    if peak <= MAX_GAIN_IDEMPOTENT {
        return false;
    }
    if peak <= 0.0 {
        *direct_u = 0.0;
        *direct_hp = 0.0;
    } else {
        let s = MAX_GAIN_IDEMPOTENT / peak;
        *direct_u *= s;
        *direct_hp *= s;
    }
    true
}

pub(in crate::solver::pass2_opt) fn project_model_direct_s2_within_6db(
    model: &mut SonaModelF64,
    tier_idx: Option<usize>,
) {
    let ro = model.ro_pole_48k;
    let sr = model.sample_rate_hz;
    if let Some(ti) = tier_idx {
        if let Some(ovr) = model.tier_overrides[ti.min(3)].as_deref_mut() {
            for c in 0..2 {
                project_direct_s2_within_6db(
                    &mut ovr.direct_s2_u_gain[c],
                    &mut ovr.direct_s2_hp_gain[c],
                    ro,
                    sr,
                );
            }
        }
        return;
    }
    for c in 0..2 {
        project_direct_s2_within_6db(
            &mut model.direct_s2_u_gain[c],
            &mut model.direct_s2_hp_gain[c],
            ro,
            sr,
        );
    }
    for ovr in model.tier_overrides.iter_mut().flatten() {
        for c in 0..2 {
            project_direct_s2_within_6db(
                &mut ovr.direct_s2_u_gain[c],
                &mut ovr.direct_s2_hp_gain[c],
                ro,
                sr,
            );
        }
    }
}

pub(super) fn clamp_direct_s2_and_resolve_tail(
    runner: &TrainRunner,
    view: &SonaModelF64,
    feats: &[f32],
    tgts_f32: &[f32],
    anchors: &[(usize, f64)],
    dims: (usize, usize),
    mut sol: Vec<f64>,
) -> Result<Vec<f64>, TrainError> {
    let (m, feat_dim) = dims;
    if sol.len() < 2 {
        return Ok(sol);
    }
    let mut dir_u = sanitize_unit_f64(sol[0], -8.0, 8.0, 0.0);
    let mut dir_hp = sanitize_unit_f64(sol[1], -8.0, 8.0, 0.0);
    if !project_direct_s2_within_6db(
        &mut dir_u,
        &mut dir_hp,
        view.ro_pole_48k,
        view.sample_rate_hz,
    ) {
        sol[0] = dir_u;
        sol[1] = dir_hp;
        return Ok(sol);
    }
    if m == 0 || feat_dim <= 2 || feats.len() < 2 * m || tgts_f32.len() < m {
        sol[0] = dir_u;
        sol[1] = dir_hp;
        return Ok(sol);
    }
    let u32_g = dir_u as f32;
    let hp32_g = dir_hp as f32;
    let adj_tgts: Vec<f32> = (0..m)
        .map(|i| tgts_f32[i] - u32_g * feats[i] - hp32_g * feats[m + i])
        .collect();
    let tail_anchors: Vec<(usize, f64)> = anchors
        .iter()
        .filter(|&&(idx, _)| idx >= 2)
        .map(|&(idx, val)| (idx - 2, val))
        .collect();
    let tail_sol = solve_ls_column_system(
        runner,
        &feats[2 * m..],
        &adj_tgts,
        &tail_anchors,
        m,
        feat_dim - 2,
    )?;
    let mut out = Vec::with_capacity(feat_dim);
    out.push(dir_u);
    out.push(dir_hp);
    out.extend_from_slice(&tail_sol);
    Ok(out)
}

pub(super) fn apply_readout_solution(
    model: &mut SonaModelF64,
    base_view: &SonaModelF64,
    tier_idx: usize,
    sol_lr: (&ChannelReadoutSol, &ChannelReadoutSol),
    sync_top_level: bool,
    blend_alpha: f64,
) {
    let (sol_l, sol_r) = sol_lr;
    let ti = tier_idx.min(3);
    let mut ovr = model.tier_overrides[ti]
        .take()
        .unwrap_or_else(|| Box::new(snapshot_prefix_from_model(model)));
    ovr.pre_conv_u_gain = model.pre_conv_u_gain;
    ovr.pre_conv_hp_gain = model.pre_conv_hp_gain;
    ovr.direct_s2_u_gain = [
        blend_readout(
            base_view.direct_s2_u_gain[0],
            sol_l.direct_s2_u,
            blend_alpha,
        ),
        blend_readout(
            base_view.direct_s2_u_gain[1],
            sol_r.direct_s2_u,
            blend_alpha,
        ),
    ];
    ovr.direct_s2_hp_gain = [
        blend_readout(
            base_view.direct_s2_hp_gain[0],
            sol_l.direct_s2_hp,
            blend_alpha,
        ),
        blend_readout(
            base_view.direct_s2_hp_gain[1],
            sol_r.direct_s2_hp,
            blend_alpha,
        ),
    ];
    for c in 0..2 {
        project_direct_s2_within_6db(
            &mut ovr.direct_s2_u_gain[c],
            &mut ovr.direct_s2_hp_gain[c],
            model.ro_pole_48k,
            model.sample_rate_hz,
        );
    }

    let n_rows = sol_l.w_ro_6_to_11.len().min(sol_r.w_ro_6_to_11.len());
    for row in 0..n_rows {
        ovr.w_ro[row][0..6].copy_from_slice(&model.w_ro[row][0..6]);
        ovr.w_ro[row][6] = blend_readout(
            base_view.w_ro[row][6],
            sol_l.w_ro_6_to_11[row][0],
            blend_alpha,
        );
        ovr.w_ro[row][7] = blend_readout(
            base_view.w_ro[row][7],
            sol_r.w_ro_6_to_11[row][0],
            blend_alpha,
        );
        ovr.w_ro[row][8] = blend_readout(
            base_view.w_ro[row][8],
            sol_l.w_ro_6_to_11[row][1],
            blend_alpha,
        );
        ovr.w_ro[row][9] = blend_readout(
            base_view.w_ro[row][9],
            sol_r.w_ro_6_to_11[row][1],
            blend_alpha,
        );
        ovr.w_ro[row][10] = blend_readout(
            base_view.w_ro[row][10],
            sol_l.w_ro_6_to_11[row][2],
            blend_alpha,
        );
        ovr.w_ro[row][11] = blend_readout(
            base_view.w_ro[row][11],
            sol_r.w_ro_6_to_11[row][2],
            blend_alpha,
        );
    }
    let f_cap = sol_l.fir.len().min(sol_r.fir.len());
    for i in 0..f_cap {
        ovr.fir_l[i] = blend_readout(base_view.fir_l[i], sol_l.fir[i], blend_alpha);
        ovr.fir_r[i] = blend_readout(base_view.fir_r[i], sol_r.fir[i], blend_alpha);
    }

    for (pos, &k) in sol_l.kautz_indices.iter().enumerate() {
        ovr.kautz_b_gamma[k] = model.kautz[k].b_gamma;
        ovr.kautz_c_re_l[k] = blend_readout(
            base_view.kautz[k].c_re_l,
            sol_l.kautz_c_re[pos],
            blend_alpha,
        );
        ovr.kautz_c_im_l[k] = blend_readout(
            base_view.kautz[k].c_im_l,
            sol_l.kautz_c_im[pos],
            blend_alpha,
        );
        ovr.kautz_c_re_r[k] = blend_readout(
            base_view.kautz[k].c_re_r,
            sol_r.kautz_c_re[pos],
            blend_alpha,
        );
        ovr.kautz_c_im_r[k] = blend_readout(
            base_view.kautz[k].c_im_r,
            sol_r.kautz_c_im[pos],
            blend_alpha,
        );
    }

    if sync_top_level {
        model.direct_s2_u_gain = ovr.direct_s2_u_gain;
        model.direct_s2_hp_gain = ovr.direct_s2_hp_gain;
        for row in 0..n_rows {
            model.w_ro[row][6..12].copy_from_slice(&ovr.w_ro[row][6..12]);
        }
        model.fir_l[..f_cap].copy_from_slice(&ovr.fir_l[..f_cap]);
        model.fir_r[..f_cap].copy_from_slice(&ovr.fir_r[..f_cap]);
        for &k in &sol_l.kautz_indices {
            model.kautz[k].c_re_l = ovr.kautz_c_re_l[k];
            model.kautz[k].c_im_l = ovr.kautz_c_im_l[k];
            model.kautz[k].c_re_r = ovr.kautz_c_re_r[k];
            model.kautz[k].c_im_r = ovr.kautz_c_im_r[k];
        }
    }
    model.tier_overrides[ti] = Some(ovr);
}

pub(super) fn append_fir_cols(
    feats: &mut Vec<f32>,
    anchors: &mut Vec<(usize, f64)>,
    pre_conv_ch: &[f64],
    existing_fir: &[f64],
    tap_count: usize,
    spec: (usize, usize, f64),
) {
    let (w, n, dry_mix) = spec;
    let mut shifted = vec![0.0_f64; n];
    for (k, &old_tap) in existing_fir.iter().enumerate().take(tap_count) {
        shifted[..k.min(n)].fill(0.0);
        if k < n {
            shifted[k..n].copy_from_slice(&pre_conv_ch[..(n - k)]);
        }
        let col_idx = anchors.len();
        for &v in &shifted[w..n] {
            feats.push((dry_mix * v) as f32);
        }
        anchors.push((col_idx, old_tap));
    }
}

pub(super) fn extract_kautz_basis_modes(
    view: &SonaModelF64,
    pre_l: &[f64],
    pre_r: &[f64],
    active_k_cap: usize,
    active_k_indices: &[usize],
    is_right: bool,
) -> Vec<(Vec<f64>, Vec<f64>)> {
    let n = pre_l.len().min(pre_r.len());
    let mut out: Vec<(Vec<f64>, Vec<f64>)> = vec![(Vec::new(), Vec::new()); active_k_indices.len()];
    let mut done = vec![false; active_k_indices.len()];
    let mut onset = vec![0.0_f64; n];
    for i in 0..active_k_indices.len() {
        if done[i] {
            continue;
        }
        let k0 = active_k_indices[i];
        let d = kautz_host_onset_delay(view.kautz[k0].onset_delay_samp, view.sample_rate_hz);
        let cc = if view.kautz[k0].c_cross.is_finite() {
            view.kautz[k0].c_cross.clamp(-2.0, 2.0)
        } else {
            0.0
        };
        let mut grp_pos = Vec::new();
        let mut grp_pairs = Vec::new();
        for j in i..active_k_indices.len() {
            if done[j] {
                continue;
            }
            let kj = active_k_indices[j];
            let dj = kautz_host_onset_delay(view.kautz[kj].onset_delay_samp, view.sample_rate_hz);
            let ccj = if view.kautz[kj].c_cross.is_finite() {
                view.kautz[kj].c_cross.clamp(-2.0, 2.0)
            } else {
                0.0
            };
            if dj == d && (ccj - cc).abs() <= 1.0e-12 {
                done[j] = true;
                grp_pos.push(j);
                grp_pairs.push(view.kautz[kj]);
            }
        }
        onset[..d.min(n)].fill(0.0);
        for t in d..n {
            onset[t] = if is_right {
                pre_r[t - d] + cc * pre_l[t - d]
            } else {
                pre_l[t - d] + cc * pre_r[t - d]
            };
        }
        let m_grp = grp_pairs.len();
        let mut stepper =
            KautzChannelStepper::new_at_sample_rate(&grp_pairs, is_right, n, view.sample_rate_hz);
        for &ut in &onset {
            let _ = stepper.step_forward_frame(ut, true);
        }
        let (sr_hist, si_hist) = stepper.state_history();
        for (p_idx, &pos) in grp_pos.iter().enumerate() {
            let mut mode_re = Vec::with_capacity(n);
            let mut mode_im = Vec::with_capacity(n);
            for t in 0..n {
                mode_re.push(sr_hist[t * m_grp + p_idx]);
                mode_im.push(si_hist[t * m_grp + p_idx]);
            }
            out[pos] = (mode_re, mode_im);
        }
    }
    let _ = active_k_cap;
    out
}

pub(super) fn append_kautz_cols(
    feats: &mut Vec<f32>,
    anchors: &mut Vec<(usize, f64)>,
    view: &SonaModelF64,
    modes: &[(Vec<f64>, Vec<f64>)],
    active_k_indices: &[usize],
    spec: (usize, usize, f64, bool),
) {
    let (w, n, dry_mix, is_right) = spec;
    for (pos, &k) in active_k_indices.iter().enumerate() {
        let (old_re, old_im) = if is_right {
            (view.kautz[k].c_re_r, view.kautz[k].c_im_r)
        } else {
            (view.kautz[k].c_re_l, view.kautz[k].c_im_l)
        };
        let (ref mode_re, ref mode_im) = modes[pos];
        let col_re = anchors.len();
        for &v in &mode_re[w..n] {
            feats.push((2.0 * dry_mix * v) as f32);
        }
        anchors.push((col_re, old_re));
        let col_im = anchors.len();
        for &v in &mode_im[w..n] {
            feats.push((-2.0 * dry_mix * v) as f32);
        }
        anchors.push((col_im, old_im));
    }
}

fn is_within_readout_bounds(sol: &[f64]) -> bool {
    let mut l1_norm = 0.0_f64;
    for &v in sol {
        if !v.is_finite() || v.abs() > VARPRO_MAX_READOUT_ABS {
            return false;
        }
        l1_norm += v.abs();
    }
    l1_norm <= VARPRO_MAX_READOUT_L1_NORM
}

pub(crate) fn solve_ls_column_system(
    runner: &TrainRunner,
    feats: &[f32],
    tgts_f32: &[f32],
    anchors: &[(usize, f64)],
    m: usize,
    feat_dim: usize,
) -> Result<Vec<f64>, TrainError> {
    let force_wide192 = matches!(
        runner.active_backend(),
        ActiveComputeBackend::CpuSimd { .. }
    );
    let (gram, rhs_v) =
        assemble_ozaki_normal_equations(runner, feats, tgts_f32, m, feat_dim, 1, force_wide192)?;
    let rhs: Vec<f64> = rhs_v.into_iter().map(|v| v[0]).collect();

    let mut last_sol = vec![0.0_f64; feat_dim];
    if let Ok((sol, _)) =
        solve_uplo_adaptive_ridge(feat_dim, &gram, &rhs, &[], Some((anchors, 1.0e-6)), 1.0e-8)
    {
        if is_within_readout_bounds(&sol) {
            return Ok(sol);
        }
        last_sol = sol;
    }

    let mut trace = 0.0_f64;
    for j in 0..feat_dim {
        trace += gram[uplo_u_index(j, j)].max(0.0);
    }
    let mean_diag = (trace / (feat_dim.max(1) as f64)).max(1.0e-12);
    let anchor_w = (1.0e-6 * mean_diag).clamp(1.0e-8, 1.0e-4);

    for &rel in &[1.0e-5_f64, 1.0e-4, 1.0e-3, 1.0e-2, 1.0e-1, 1.0, 10.0] {
        let ridge = (rel * mean_diag).max(1.0e-5);
        if let Ok((sol, _)) =
            solve_uplo_adaptive_ridge(feat_dim, &gram, &rhs, &[], Some((anchors, anchor_w)), ridge)
        {
            let within = is_within_readout_bounds(&sol);
            last_sol = sol;
            if within {
                return Ok(last_sol);
            }
        }
    }

    let mut max_abs = 0.0_f64;
    let mut l1_norm = 0.0_f64;
    for v in &mut last_sol {
        if !v.is_finite() {
            *v = 0.0;
        } else {
            let av = v.abs();
            max_abs = max_abs.max(av);
            l1_norm += av;
        }
    }
    let scale = (VARPRO_MAX_READOUT_ABS / max_abs.max(1.0e-12))
        .min(VARPRO_MAX_READOUT_L1_NORM / l1_norm.max(1.0e-12))
        .min(1.0);
    for v in &mut last_sol {
        *v *= scale;
    }
    Ok(last_sol)
}

pub(super) fn unpack_core_and_fir_sol(
    sol: &[f64],
    n_rows: usize,
    fir_taps: usize,
) -> (f64, f64, Vec<[f64; 3]>, Vec<f64>) {
    let direct_s2_u = sanitize_unit_f64(sol[0], -8.0, 8.0, 0.0);
    let direct_s2_hp = sanitize_unit_f64(sol[1], -8.0, 8.0, 0.0);
    let mut cursor = 2_usize;
    let mut w_ro_6_to_11 = Vec::with_capacity(n_rows);
    for _ in 0..n_rows {
        w_ro_6_to_11.push([
            sanitize_unit_f64(sol[cursor], -8.0, 8.0, 0.0),
            sanitize_unit_f64(sol[cursor + 1], -8.0, 8.0, 0.0),
            sanitize_unit_f64(sol[cursor + 2], -8.0, 8.0, 0.0),
        ]);
        cursor += 3;
    }
    let fir: Vec<f64> = sol[cursor..(cursor + fir_taps)]
        .iter()
        .map(|&v| sanitize_unit_f64(v, -16.0, 16.0, 0.0))
        .collect();
    (direct_s2_u, direct_s2_hp, w_ro_6_to_11, fir)
}

/// Builds normalized `5 ms` inverse-RMS envelope sample weights over `[0..m)` so quiet
/// multi-level regimes carry equal relative weight without panicking for short `m < 16` windows.
pub(super) fn compute_inverse_rms_sample_weights_f32(
    tgt_l: &[f64],
    tgt_r: &[f64],
    sample_rate_hz: f64,
) -> Vec<f32> {
    let m = tgt_l.len().min(tgt_r.len());
    if m == 0 {
        return Vec::new();
    }
    let m_eff = m.max(1);
    let box_len = ((0.005 * sample_rate_hz).round() as usize).clamp(16.min(m_eff), m_eff);
    let half_box = box_len / 2;
    let mut pref_sq = Vec::with_capacity(m + 1);
    pref_sq.push(0.0_f64);
    let mut acc_sq = 0.0_f64;
    for i in 0..m {
        acc_sq += 0.5 * (tgt_l[i] * tgt_l[i] + tgt_r[i] * tgt_r[i]);
        pref_sq.push(acc_sq);
    }
    let mut env = vec![0.0_f64; m];
    let mut peak_env = 0.0_f64;
    for i in 0..m {
        let lo = i.saturating_sub(half_box);
        let hi = (i + half_box + 1).min(m);
        let rms = ((pref_sq[hi] - pref_sq[lo]) / ((hi - lo) as f64))
            .max(0.0)
            .sqrt();
        env[i] = rms;
        if rms > peak_env {
            peak_env = rms;
        }
    }
    let env_floor = (0.08 * peak_env).max(1.0e-9);
    let mut sw = vec![0.0_f64; m];
    let mut sum_sw2 = 0.0_f64;
    for i in 0..m {
        let w_i = 1.0 / env[i].max(env_floor);
        sw[i] = w_i;
        sum_sw2 += w_i * w_i;
    }
    let norm_sw = ((m as f64) / sum_sw2.max(1.0e-18)).sqrt();
    sw.into_iter().map(|v| (v * norm_sw) as f32).collect()
}

/// Multiplies each `m`-sample column in `buf[start..]` elementwise by `sw_f32`.
pub(super) fn scale_cols_in_place(buf: &mut [f32], start: usize, sw_f32: &[f32]) {
    let m = sw_f32.len();
    if m == 0 || start >= buf.len() {
        return;
    }
    for col_chunk in buf[start..].chunks_exact_mut(m.max(1)) {
        for (dst, &w_i) in col_chunk.iter_mut().zip(sw_f32.iter()) {
            *dst *= w_i;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clamp_direct_s2_and_resolve_tail_enforces_6db_and_fir_absorbs_residual() {
        let runner = TrainRunner::cpu();
        let m = 256_usize;
        let view = SonaModelF64::new(48_000.0);
        // Col 0 = u[t], Col 1 = 0, Col 2 = u[t] (FIR[0] when pre_conv_u = 1.0).
        // Unconstrained solution with tiny ridge puts huge opposite weights on direct_s2_u and fir[0]
        // or direct_s2_u = 3.0 when anchored/collinear; test explicit direct clamp + FIR compensation.
        let mut feats = Vec::with_capacity(3 * m);
        let u_sig: Vec<f32> = (0..m).map(|t| ((t as f32) * 0.13).sin()).collect();
        feats.extend_from_slice(&u_sig);
        feats.extend(core::iter::repeat_n(0.0_f32, m));
        feats.extend_from_slice(&u_sig);
        // Target = 2.6 * u[t], so unconstrained direct_s2_u (when anchored near 3.0) exceeds +6 dB,
        // or direct clamp forces fir[0] to absorb 2.6 - direct_s2_u_clamped.
        let tgts: Vec<f32> = u_sig.iter().map(|&v| 2.6 * v).collect();
        let anchors = vec![(0, 3.0), (1, 0.0), (2, 0.0)];
        let sol = vec![2.6_f64, 0.0, 0.0];
        let clamped =
            clamp_direct_s2_and_resolve_tail(&runner, &view, &feats, &tgts, &anchors, (m, 3), sol)
                .unwrap();
        let mags = evaluate_readout_spectral_magnitudes(
            &[clamped[0], clamped[1]],
            view.ro_pole_48k,
            view.sample_rate_hz,
            32,
        );
        let peak = mags.iter().copied().fold(0.0_f64, f64::max);
        assert!(peak <= MAX_GAIN_IDEMPOTENT + 1.0e-12);
        assert!((clamped[0] + clamped[2] - 2.6).abs() < 1.0e-3);

        // Non-finite inputs must project cleanly to 0.0 (never skipped by f64::max folding NaN)
        // and m == 0 must return safely with finite clamped sol[0..2].
        let (mut nan_u, mut inf_hp) = (f64::NAN, f64::INFINITY);
        assert!(project_direct_s2_within_6db(
            &mut nan_u,
            &mut inf_hp,
            0.5,
            48_000.0
        ));
        assert_eq!((nan_u, inf_hp), (0.0, 0.0));
        let nan_sol = clamp_direct_s2_and_resolve_tail(
            &runner,
            &view,
            &feats,
            &tgts,
            &anchors,
            (m, 3),
            vec![f64::NAN, 0.5, 0.0],
        )
        .unwrap();
        assert_eq!((nan_sol[0], nan_sol[1]), (0.0, 0.5));
        let empty_m = clamp_direct_s2_and_resolve_tail(
            &runner,
            &view,
            &[],
            &[],
            &[],
            (0, 3),
            vec![3.0, 0.0, 0.0],
        )
        .unwrap();
        assert!((empty_m[0] - MAX_GAIN_IDEMPOTENT).abs() < 1.0e-12 && empty_m[1] == 0.0);
    }
}
