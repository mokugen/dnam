//! Column-normalized Levenberg-Marquardt Gram OLS and scale-aware Adam basis weight search
//! for orthogonalized `CoreQuad[0]` nonlinear lanes.

use crate::error::TrainError;

use super::super::super::super::super::model::SonaModelF64;
use super::super::super::VarProSyncCtx;
use super::OrthogonalCoreLane;

fn eval_basis_combo_loss(
    ctx: &VarProSyncCtx<'_>,
    y_lin_tgt: (&[f64], &[f64]),
    lanes: &[OrthogonalCoreLane],
    w_lr: (&[f64], &[f64]),
    gl_gr: Option<(&mut [f64], &mut [f64])>,
    bufs: (&mut Vec<f64>, &mut Vec<f64>),
) -> Result<f64, TrainError> {
    let (y_tgt_l, y_tgt_r) = y_lin_tgt;
    let (w_l, w_r) = w_lr;
    let (pred_l, pred_r) = bufs;
    pred_l.copy_from_slice(y_tgt_l);
    pred_r.copy_from_slice(y_tgt_r);
    for (k, lane) in lanes.iter().enumerate() {
        let wl = w_l[k];
        let wr = w_r[k];
        if wl.abs() > 0.0 {
            for (dst, &rk) in pred_l.iter_mut().zip(&lane.r_l) {
                *dst += wl * rk;
            }
        }
        if wr.abs() > 0.0 {
            for (dst, &rk) in pred_r.iter_mut().zip(&lane.r_r) {
                *dst += wr * rk;
            }
        }
    }
    let bd = if let Some((gl, gr)) = gl_gr {
        ctx.loss_eval
            .eval_and_adjoint(pred_l, pred_r, &ctx.weights, Some(gl), Some(gr))?
    } else {
        ctx.loss_eval
            .eval_and_adjoint(pred_l, pred_r, &ctx.weights, None, None)?
    };
    let l2_pen: f64 = 1.0e-7
        * lanes
            .iter()
            .enumerate()
            .map(|(k, lane)| {
                let sl = w_l[k] * lane.rms_lr[0];
                let sr = w_r[k] * lane.rms_lr[1];
                sl * sl + sr * sr
            })
            .sum::<f64>();
    Ok(bd.total + l2_pen)
}

fn adam_search_orthogonal_weights(
    ctx: &VarProSyncCtx<'_>,
    y_lin_tgt: (&[f64], &[f64]),
    lanes: &[OrthogonalCoreLane],
    init_lr: (&[f64], &[f64]),
    active_mask: &[bool],
    steps: usize,
) -> Result<(f64, Vec<f64>, Vec<f64>), TrainError> {
    let n = ctx.pairs.aligned_len();
    let k_len = lanes.len();
    let w0 = ctx.warmup.min(n.saturating_sub(1));
    let sample_count = n.saturating_sub(w0).max(1) as f64;
    let res_rms_l = (y_lin_tgt.0[w0..n]
        .iter()
        .zip(&ctx.pairs.target_l[w0..n])
        .map(|(&yl, &t)| (t - yl) * (t - yl))
        .sum::<f64>()
        / sample_count)
        .sqrt()
        .max(1.0e-4);
    let res_rms_r = (y_lin_tgt.1[w0..n]
        .iter()
        .zip(&ctx.pairs.target_r[w0..n])
        .map(|(&yr, &t)| (t - yr) * (t - yr))
        .sum::<f64>()
        / sample_count)
        .sqrt()
        .max(1.0e-4);

    let mut w_l = init_lr.0.to_vec();
    let mut w_r = init_lr.1.to_vec();
    for k in 0..k_len {
        if !active_mask[k] {
            w_l[k] = 0.0;
            w_r[k] = 0.0;
        }
    }
    let mut pred_l = vec![0.0_f64; n];
    let mut pred_r = vec![0.0_f64; n];
    let mut gl = vec![0.0_f64; n];
    let mut gr = vec![0.0_f64; n];
    let mut m_l = vec![0.0_f64; k_len];
    let mut v_l = vec![0.0_f64; k_len];
    let mut m_r = vec![0.0_f64; k_len];
    let mut v_r = vec![0.0_f64; k_len];

    let mut best_loss = f64::INFINITY;
    let mut best_w_l = w_l.clone();
    let mut best_w_r = w_r.clone();
    let (b1, b2, eps) = (0.9_f64, 0.999_f64, 1.0e-8_f64);

    for step in 0..steps {
        let loss = eval_basis_combo_loss(
            ctx,
            y_lin_tgt,
            lanes,
            (&w_l, &w_r),
            Some((&mut gl, &mut gr)),
            (&mut pred_l, &mut pred_r),
        )?;
        if loss.is_finite() && loss < best_loss {
            best_loss = loss;
            best_w_l.copy_from_slice(&w_l);
            best_w_r.copy_from_slice(&w_r);
        }
        let cos_decay =
            0.5 * (1.0 + (core::f64::consts::PI * (step as f64) / (steps as f64)).cos());
        let bc1 = 1.0 - b1.powi((step + 1) as i32);
        let bc2 = 1.0 - b2.powi((step + 1) as i32);
        for (k, lane) in lanes.iter().enumerate() {
            if !active_mask[k] {
                continue;
            }
            let pen_l = 2.0e-7 * w_l[k] * lane.rms_lr[0] * lane.rms_lr[0];
            let pen_r = 2.0e-7 * w_r[k] * lane.rms_lr[1] * lane.rms_lr[1];
            let grad_l: f64 = gl.iter().zip(&lane.r_l).map(|(&g, &r)| g * r).sum::<f64>() + pen_l;
            let grad_r: f64 = gr.iter().zip(&lane.r_r).map(|(&g, &r)| g * r).sum::<f64>() + pen_r;
            m_l[k] = b1 * m_l[k] + (1.0 - b1) * grad_l;
            v_l[k] = b2 * v_l[k] + (1.0 - b2) * grad_l * grad_l;
            m_r[k] = b1 * m_r[k] + (1.0 - b1) * grad_r;
            v_r[k] = b2 * v_r[k] + (1.0 - b2) * grad_r * grad_r;
            let lr_l =
                0.08 * cos_decay * (res_rms_l / lane.rms_lr[0].max(1.0e-9)).clamp(1.0e-3, 1.0);
            let lr_r =
                0.08 * cos_decay * (res_rms_r / lane.rms_lr[1].max(1.0e-9)).clamp(1.0e-3, 1.0);
            let step_l = lr_l * (m_l[k] / bc1) / ((v_l[k] / bc2).sqrt() + eps);
            let step_r = lr_r * (m_r[k] / bc1) / ((v_r[k] / bc2).sqrt() + eps);
            w_l[k] = (w_l[k] - step_l).clamp(-4.0, 4.0);
            w_r[k] = (w_r[k] - step_r).clamp(-4.0, 4.0);
        }
    }
    let fin_loss = eval_basis_combo_loss(
        ctx,
        y_lin_tgt,
        lanes,
        (&w_l, &w_r),
        None,
        (&mut pred_l, &mut pred_r),
    )?;
    if fin_loss.is_finite() && fin_loss < best_loss {
        best_loss = fin_loss;
        best_w_l = w_l;
        best_w_r = w_r;
    }
    Ok((best_loss, best_w_l, best_w_r))
}

fn solve_normalized_gram(
    g_raw: &[Vec<f64>],
    b_raw: &[f64],
    scale: &[f64],
    lambda: f64,
) -> Option<Vec<f64>> {
    let k = g_raw.len();
    let mut g = vec![vec![0.0_f64; k]; k];
    let mut b = vec![0.0_f64; k];
    for i in 0..k {
        b[i] = b_raw[i] / scale[i];
        for j in 0..k {
            g[i][j] = g_raw[i][j] / (scale[i] * scale[j]);
        }
        g[i][i] += lambda;
    }
    for col in 0..k {
        let mut piv = col;
        for r in (col + 1)..k {
            if g[r][col].abs() > g[piv][col].abs() {
                piv = r;
            }
        }
        if piv != col {
            g.swap(col, piv);
            b.swap(col, piv);
        }
        let d = g[col][col];
        if d.abs() <= 1.0e-18 {
            return None;
        }
        for r in (col + 1)..k {
            let f = g[r][col] / d;
            for c in col..k {
                g[r][c] -= f * g[col][c];
            }
            b[r] -= f * b[col];
        }
    }
    let mut alpha = vec![0.0_f64; k];
    for r in (0..k).rev() {
        let mut s = b[r];
        for c in (r + 1)..k {
            s -= g[r][c] * alpha[c];
        }
        alpha[r] = s / g[r][r];
    }
    let sol: Vec<f64> = (0..k).map(|r| alpha[r] / scale[r]).collect();
    Some(sol)
}

fn solve_channel_lanes_ols(
    lanes: &[OrthogonalCoreLane],
    lin_tgt: &[f64],
    tgt: &[f64],
    warmup: usize,
    is_right: bool,
) -> Vec<f64> {
    let k = lanes.len();
    let n = lin_tgt.len().min(tgt.len());
    let w0 = warmup.min(n.saturating_sub(1));
    if k == 0 || n <= w0 {
        return vec![0.0; k];
    }
    let ch_r = |i: usize| {
        if is_right {
            &lanes[i].r_r
        } else {
            &lanes[i].r_l
        }
    };
    let mut g_raw = vec![vec![0.0_f64; k]; k];
    let mut b_raw = vec![0.0_f64; k];
    for t in w0..n {
        let res = tgt[t] - lin_tgt[t];
        for i in 0..k {
            let ri = ch_r(i)[t];
            b_raw[i] += ri * res;
            for j in i..k {
                g_raw[i][j] += ri * ch_r(j)[t];
            }
        }
    }
    for i in 0..k {
        for j in 0..i {
            g_raw[i][j] = g_raw[j][i];
        }
    }
    let scale: Vec<f64> = (0..k).map(|i| g_raw[i][i].max(1.0e-18).sqrt()).collect();
    for lambda in [1.0e-3_f64, 1.0e-2, 1.0e-1, 1.0] {
        if let Some(mut sol) = solve_normalized_gram(&g_raw, &b_raw, &scale, lambda) {
            let max_abs = sol.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            if max_abs <= 1.5 || lambda >= 1.0 {
                for v in &mut sol {
                    *v = v.clamp(-4.0, 4.0);
                }
                return sol;
            }
        }
    }
    vec![0.0; k]
}

pub(super) fn search_orthogonal_lane_weights(
    ctx: &VarProSyncCtx<'_>,
    base_view: &SonaModelF64,
    lin_tgt_lr: (&[f64], &[f64]),
    lanes: &[OrthogonalCoreLane],
    use_pre_conv: bool,
) -> Result<(f64, Vec<f64>, Vec<f64>), TrainError> {
    let k_len = lanes.len();
    let (col_l, col_r) = if use_pre_conv { (0, 1) } else { (6, 7) };
    let init_w_l: Vec<f64> = lanes.iter().map(|l| base_view.w_ro[l.row][col_l]).collect();
    let init_w_r: Vec<f64> = lanes.iter().map(|l| base_view.w_ro[l.row][col_r]).collect();
    let zero_w = vec![0.0_f64; k_len];
    let all_mask = vec![true; k_len];

    let n = ctx.pairs.aligned_len();
    let ols_l = solve_channel_lanes_ols(
        lanes,
        lin_tgt_lr.0,
        &ctx.pairs.target_l[..n],
        ctx.warmup,
        false,
    );
    let ols_r = solve_channel_lanes_ols(
        lanes,
        lin_tgt_lr.1,
        &ctx.pairs.target_r[..n],
        ctx.warmup,
        true,
    );

    let mut best =
        adam_search_orthogonal_weights(ctx, lin_tgt_lr, lanes, (&ols_l, &ols_r), &all_mask, 12)?;
    let from_zero =
        adam_search_orthogonal_weights(ctx, lin_tgt_lr, lanes, (&zero_w, &zero_w), &all_mask, 16)?;
    if from_zero.0 < best.0 {
        best = from_zero;
    }
    if init_w_l.iter().chain(&init_w_r).any(|&v| v.abs() > 1.0e-6) {
        let from_init = adam_search_orthogonal_weights(
            ctx,
            lin_tgt_lr,
            lanes,
            (&init_w_l, &init_w_r),
            &all_mask,
            16,
        )?;
        if from_init.0 < best.0 {
            best = from_init;
        }
    }
    for k in 0..k_len {
        let mut mask = vec![false; k_len];
        mask[k] = true;
        let sl = solve_channel_lanes_ols(
            &lanes[k..=k],
            lin_tgt_lr.0,
            &ctx.pairs.target_l[..n],
            ctx.warmup,
            false,
        );
        let sr = solve_channel_lanes_ols(
            &lanes[k..=k],
            lin_tgt_lr.1,
            &ctx.pairs.target_r[..n],
            ctx.warmup,
            true,
        );
        let mut s_wl = vec![0.0; k_len];
        let mut s_wr = vec![0.0; k_len];
        s_wl[k] = sl[0];
        s_wr[k] = sr[0];
        let single =
            adam_search_orthogonal_weights(ctx, lin_tgt_lr, lanes, (&s_wl, &s_wr), &mask, 10)?;
        if single.0 < best.0 {
            best = single;
        }
    }
    Ok(best)
}
