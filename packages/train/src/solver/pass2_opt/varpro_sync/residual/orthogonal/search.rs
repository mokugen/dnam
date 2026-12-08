//! Column-normalized Levenberg-Marquardt Gram OLS (unweighted + envelope-normalized) and
//! scale-invariant `SsBroyden` basis weight search for orthogonalized `CoreQuad[0]` nonlinear lanes.

use crate::error::TrainError;
use crate::linalg::{ParamBoundSpec, SsBroydenConfig, SsBroydenState};

use super::super::super::super::super::model::SonaModelF64;
use super::super::super::VarProSyncCtx;
use super::OrthogonalCoreLane;

const ENV_NORM_HALF_WIN: usize = 32;
const ENV_NORM_FLOOR_SQ: f64 = 1.0e-5;
const ENV_SILENCE_SQ: f64 = 1.0e-12;
const OLS_MAX_ABS_BOUND: f64 = 4.0;
const SYM_TIE_REL_MARGIN: f64 = 1.001;

const _: () = assert!(
    ENV_NORM_HALF_WIN >= 8
        && ENV_NORM_FLOOR_SQ > ENV_SILENCE_SQ
        && OLS_MAX_ABS_BOUND == 4.0
        && SYM_TIE_REL_MARGIN >= 1.0
);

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

fn eval_basis_combo_grad(
    ctx: &VarProSyncCtx<'_>,
    y_lin_tgt: (&[f64], &[f64]),
    lanes: &[OrthogonalCoreLane],
    w_lr: (&[f64], &[f64]),
    grad_lr: Option<(&mut [f64], &mut [f64])>,
    bufs: (&mut Vec<f64>, &mut Vec<f64>, &mut Vec<f64>, &mut Vec<f64>),
) -> Result<f64, TrainError> {
    let (pred_l, pred_r, gl, gr) = bufs;
    if let Some((out_gl, out_gr)) = grad_lr {
        let loss = eval_basis_combo_loss(
            ctx,
            y_lin_tgt,
            lanes,
            w_lr,
            Some((gl, gr)),
            (pred_l, pred_r),
        )?;
        let (w_l, w_r) = w_lr;
        for (k, lane) in lanes.iter().enumerate() {
            let pen_l = 2.0e-7 * w_l[k] * lane.rms_lr[0] * lane.rms_lr[0];
            let pen_r = 2.0e-7 * w_r[k] * lane.rms_lr[1] * lane.rms_lr[1];
            out_gl[k] = gl.iter().zip(&lane.r_l).map(|(&g, &r)| g * r).sum::<f64>() + pen_l;
            out_gr[k] = gr.iter().zip(&lane.r_r).map(|(&g, &r)| g * r).sum::<f64>() + pen_r;
        }
        Ok(loss)
    } else {
        eval_basis_combo_loss(ctx, y_lin_tgt, lanes, w_lr, None, (pred_l, pred_r))
    }
}

fn ssbroyden_search_orthogonal_weights(
    ctx: &VarProSyncCtx<'_>,
    y_lin_tgt: (&[f64], &[f64]),
    lanes: &[OrthogonalCoreLane],
    init_lr: (&[f64], &[f64]),
    active_mask: &[bool],
    max_iters: usize,
) -> Result<(f64, Vec<f64>, Vec<f64>), TrainError> {
    let n = ctx.pairs.aligned_len();
    let k_len = lanes.len();
    let active_indices: Vec<usize> = (0..k_len).filter(|&k| active_mask[k]).collect();
    let mut pred_l = vec![0.0_f64; n];
    let mut pred_r = vec![0.0_f64; n];
    let mut gl = vec![0.0_f64; n];
    let mut gr = vec![0.0_f64; n];
    if active_indices.is_empty() {
        let zero = vec![0.0_f64; k_len];
        let l0 = eval_basis_combo_loss(
            ctx,
            y_lin_tgt,
            lanes,
            (&zero, &zero),
            None,
            (&mut pred_l, &mut pred_r),
        )?;
        return Ok((l0, zero.clone(), zero));
    }

    let m_act = active_indices.len();
    let mut init_x = Vec::with_capacity(2 * m_act);
    for &k in &active_indices {
        init_x.push(init_lr.0[k].clamp(-OLS_MAX_ABS_BOUND, OLS_MAX_ABS_BOUND));
    }
    for &k in &active_indices {
        init_x.push(init_lr.1[k].clamp(-OLS_MAX_ABS_BOUND, OLS_MAX_ABS_BOUND));
    }
    let bounds = vec![
        ParamBoundSpec::Box {
            lo: -OLS_MAX_ABS_BOUND,
            hi: OLS_MAX_ABS_BOUND,
        };
        2 * m_act
    ];
    let cfg = SsBroydenConfig {
        max_iters,
        dense_dim_threshold: 32,
        broyden_phi: 0.0,
        max_line_search: 8,
        rel_tol: 1.0e-8,
        patience: 4,
        max_step_norm: 4.0,
        ..SsBroydenConfig::default()
    };

    let mut w_l = vec![0.0_f64; k_len];
    let mut w_r = vec![0.0_f64; k_len];
    let mut g_l = vec![0.0_f64; k_len];
    let mut g_r = vec![0.0_f64; k_len];

    let res = SsBroydenState::minimize_scaled(&init_x, &bounds, None, &cfg, |px, gx_opt| {
        w_l.fill(0.0);
        w_r.fill(0.0);
        for (pos, &k) in active_indices.iter().enumerate() {
            w_l[k] = px[pos];
            w_r[k] = px[m_act + pos];
        }
        let need_grad = gx_opt.is_some();
        let loss = eval_basis_combo_grad(
            ctx,
            y_lin_tgt,
            lanes,
            (&w_l, &w_r),
            need_grad.then_some((&mut g_l, &mut g_r)),
            (&mut pred_l, &mut pred_r, &mut gl, &mut gr),
        )?;
        if let Some(gx) = gx_opt {
            for (pos, &k) in active_indices.iter().enumerate() {
                gx[pos] = g_l[k];
                gx[m_act + pos] = g_r[k];
            }
        }
        Ok(loss)
    })?;

    w_l.fill(0.0);
    w_r.fill(0.0);
    for (pos, &k) in active_indices.iter().enumerate() {
        w_l[k] = res.best_params[pos];
        w_r[k] = res.best_params[m_act + pos];
    }
    Ok((res.best_loss, w_l, w_r))
}

fn ssbroyden_search_symmetric_weights(
    ctx: &VarProSyncCtx<'_>,
    y_lin_tgt: (&[f64], &[f64]),
    lanes: &[OrthogonalCoreLane],
    init_sym: &[f64],
    max_iters: usize,
) -> Result<(f64, Vec<f64>, Vec<f64>), TrainError> {
    let n = ctx.pairs.aligned_len();
    let k_len = lanes.len();
    let mut pred_l = vec![0.0_f64; n];
    let mut pred_r = vec![0.0_f64; n];
    let mut gl = vec![0.0_f64; n];
    let mut gr = vec![0.0_f64; n];
    if k_len == 0 {
        return Ok((f64::INFINITY, Vec::new(), Vec::new()));
    }
    let init_x: Vec<f64> = init_sym
        .iter()
        .map(|v| v.clamp(-OLS_MAX_ABS_BOUND, OLS_MAX_ABS_BOUND))
        .collect();
    let bounds = vec![
        ParamBoundSpec::Box {
            lo: -OLS_MAX_ABS_BOUND,
            hi: OLS_MAX_ABS_BOUND,
        };
        k_len
    ];
    let cfg = SsBroydenConfig {
        max_iters,
        dense_dim_threshold: 32,
        broyden_phi: 0.0,
        max_line_search: 8,
        rel_tol: 1.0e-8,
        patience: 4,
        max_step_norm: 4.0,
        ..SsBroydenConfig::default()
    };
    let mut g_l = vec![0.0_f64; k_len];
    let mut g_r = vec![0.0_f64; k_len];
    let res = SsBroydenState::minimize_scaled(&init_x, &bounds, None, &cfg, |px, gx_opt| {
        let need_grad = gx_opt.is_some();
        let loss = eval_basis_combo_grad(
            ctx,
            y_lin_tgt,
            lanes,
            (px, px),
            need_grad.then_some((&mut g_l, &mut g_r)),
            (&mut pred_l, &mut pred_r, &mut gl, &mut gr),
        )?;
        if let Some(gx) = gx_opt {
            for k in 0..k_len {
                gx[k] = g_l[k] + g_r[k];
            }
        }
        Ok(loss)
    })?;
    Ok((res.best_loss, res.best_params.clone(), res.best_params))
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

fn compute_local_env_weights(tgt: &[f64], w0: usize, n: usize) -> Vec<f64> {
    let mut weights = vec![0.0_f64; n];
    if n <= w0 {
        return weights;
    }
    let mut pref = vec![0.0_f64; n + 1];
    for t in 0..n {
        pref[t + 1] = pref[t] + tgt[t] * tgt[t];
    }
    for t in w0..n {
        let lo = t.saturating_sub(ENV_NORM_HALF_WIN).max(w0);
        let hi = (t + ENV_NORM_HALF_WIN + 1).min(n);
        let cnt = (hi - lo).max(1) as f64;
        let env_sq = (pref[hi] - pref[lo]) / cnt;
        weights[t] = if env_sq > ENV_SILENCE_SQ {
            1.0 / (env_sq + ENV_NORM_FLOOR_SQ)
        } else {
            0.0
        };
    }
    weights
}

fn solve_channel_lanes_ols_weighted(
    lanes: &[OrthogonalCoreLane],
    lin_tgt: &[f64],
    tgt: &[f64],
    warmup: usize,
    is_right: bool,
    sample_weights: Option<&[f64]>,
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
        let wt = sample_weights.map_or(1.0, |sw| sw[t]);
        if wt <= 0.0 {
            continue;
        }
        let res = tgt[t] - lin_tgt[t];
        for i in 0..k {
            let ri = ch_r(i)[t];
            let w_ri = wt * ri;
            b_raw[i] += w_ri * res;
            for j in i..k {
                g_raw[i][j] += w_ri * ch_r(j)[t];
            }
        }
    }
    for i in 0..k {
        for j in 0..i {
            g_raw[i][j] = g_raw[j][i];
        }
    }
    let scale: Vec<f64> = (0..k).map(|i| g_raw[i][i].max(1.0e-18).sqrt()).collect();
    for lambda in [1.0e-6_f64, 1.0e-5, 1.0e-4, 1.0e-3, 1.0e-2, 1.0e-1, 1.0] {
        if let Some(mut sol) = solve_normalized_gram(&g_raw, &b_raw, &scale, lambda) {
            let max_abs = sol.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            if max_abs <= OLS_MAX_ABS_BOUND || lambda >= 1.0 {
                for v in &mut sol {
                    *v = v.clamp(-OLS_MAX_ABS_BOUND, OLS_MAX_ABS_BOUND);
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
    let w0 = ctx.warmup.min(n.saturating_sub(1));
    let ols_l = solve_channel_lanes_ols_weighted(
        lanes,
        lin_tgt_lr.0,
        &ctx.pairs.target_l[..n],
        ctx.warmup,
        false,
        None,
    );
    let ols_r = solve_channel_lanes_ols_weighted(
        lanes,
        lin_tgt_lr.1,
        &ctx.pairs.target_r[..n],
        ctx.warmup,
        true,
        None,
    );

    let env_wt_l = compute_local_env_weights(&ctx.pairs.target_l[..n], w0, n);
    let env_wt_r = compute_local_env_weights(&ctx.pairs.target_r[..n], w0, n);
    let env_ols_l = solve_channel_lanes_ols_weighted(
        lanes,
        lin_tgt_lr.0,
        &ctx.pairs.target_l[..n],
        ctx.warmup,
        false,
        Some(&env_wt_l),
    );
    let env_ols_r = solve_channel_lanes_ols_weighted(
        lanes,
        lin_tgt_lr.1,
        &ctx.pairs.target_r[..n],
        ctx.warmup,
        true,
        Some(&env_wt_r),
    );

    let mut pred_l = vec![0.0_f64; n];
    let mut pred_r = vec![0.0_f64; n];
    let env_loss = eval_basis_combo_loss(
        ctx,
        lin_tgt_lr,
        lanes,
        (&env_ols_l, &env_ols_r),
        None,
        (&mut pred_l, &mut pred_r),
    )?;
    let ols_loss = eval_basis_combo_loss(
        ctx,
        lin_tgt_lr,
        lanes,
        (&ols_l, &ols_r),
        None,
        (&mut pred_l, &mut pred_r),
    )?;
    let (seed_ols_l, seed_ols_r) = if env_loss <= ols_loss {
        (&env_ols_l, &env_ols_r)
    } else {
        (&ols_l, &ols_r)
    };

    let sym_seed: Vec<f64> = (0..k_len)
        .map(|k| 0.5 * (seed_ols_l[k] + seed_ols_r[k]))
        .collect();
    let other_ols: (&[f64], &[f64]) = if env_loss <= ols_loss {
        (&ols_l, &ols_r)
    } else {
        (&env_ols_l, &env_ols_r)
    };
    let has_init = init_w_l.iter().chain(&init_w_r).any(|&v| v.abs() > 1.0e-6);

    #[cfg(not(target_arch = "wasm32"))]
    {
        enum OrthoSearchTask<'a> {
            Full {
                init_l: &'a [f64],
                init_r: &'a [f64],
            },
            Sym,
            Single {
                s_wl: Vec<f64>,
                s_wr: Vec<f64>,
                mask: Vec<bool>,
            },
        }
        let mut tasks = Vec::with_capacity(5 + k_len);
        tasks.push(OrthoSearchTask::Full {
            init_l: seed_ols_l,
            init_r: seed_ols_r,
        });
        tasks.push(OrthoSearchTask::Full {
            init_l: other_ols.0,
            init_r: other_ols.1,
        });
        tasks.push(OrthoSearchTask::Full {
            init_l: &zero_w,
            init_r: &zero_w,
        });
        if has_init {
            tasks.push(OrthoSearchTask::Full {
                init_l: &init_w_l,
                init_r: &init_w_r,
            });
        }
        let sym_task_idx = tasks.len();
        tasks.push(OrthoSearchTask::Sym);
        for k in 0..k_len {
            let mut mask = vec![false; k_len];
            mask[k] = true;
            let sl = solve_channel_lanes_ols_weighted(
                &lanes[k..=k],
                lin_tgt_lr.0,
                &ctx.pairs.target_l[..n],
                ctx.warmup,
                false,
                Some(&env_wt_l),
            );
            let sr = solve_channel_lanes_ols_weighted(
                &lanes[k..=k],
                lin_tgt_lr.1,
                &ctx.pairs.target_r[..n],
                ctx.warmup,
                true,
                Some(&env_wt_r),
            );
            let mut s_wl = vec![0.0; k_len];
            let mut s_wr = vec![0.0; k_len];
            s_wl[k] = sl[0];
            s_wr[k] = sr[0];
            tasks.push(OrthoSearchTask::Single { s_wl, s_wr, mask });
        }

        type OrthoSearchResult = Result<(f64, Vec<f64>, Vec<f64>), TrainError>;
        let run_task = |task: &OrthoSearchTask<'_>| -> OrthoSearchResult {
            match task {
                OrthoSearchTask::Full { init_l, init_r } => ssbroyden_search_orthogonal_weights(
                    ctx,
                    lin_tgt_lr,
                    lanes,
                    (init_l, init_r),
                    &all_mask,
                    24,
                ),
                OrthoSearchTask::Sym => {
                    ssbroyden_search_symmetric_weights(ctx, lin_tgt_lr, lanes, &sym_seed, 24)
                }
                OrthoSearchTask::Single { s_wl, s_wr, mask } => {
                    ssbroyden_search_orthogonal_weights(
                        ctx,
                        lin_tgt_lr,
                        lanes,
                        (s_wl, s_wr),
                        mask,
                        12,
                    )
                }
            }
        };

        let workers = std::thread::available_parallelism()
            .map_or(4, |c| c.get())
            .min(tasks.len());
        let mut outcomes: Vec<Option<OrthoSearchResult>> = (0..tasks.len()).map(|_| None).collect();
        if workers > 1 && crate::cpu::core_and_adjoint::inner_quad_threads_allowed() {
            let next_idx = std::sync::atomic::AtomicUsize::new(0);
            let tasks_ref = &tasks;
            let next_ref = &next_idx;
            let mut per_worker = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(workers - 1);
                for _ in 1..workers {
                    handles.push(s.spawn(move || {
                        let _guard = crate::cpu::core_and_adjoint::enter_parallel_tier();
                        let mut local = Vec::new();
                        loop {
                            let idx = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if idx >= tasks_ref.len() {
                                break;
                            }
                            local.push((idx, run_task(&tasks_ref[idx])));
                        }
                        local
                    }));
                }
                let _guard = crate::cpu::core_and_adjoint::enter_parallel_tier();
                let mut all_local = Vec::new();
                loop {
                    let idx = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if idx >= tasks_ref.len() {
                        break;
                    }
                    all_local.push((idx, run_task(&tasks_ref[idx])));
                }
                for h in handles {
                    if let Ok(v) = h.join() {
                        all_local.extend(v);
                    }
                }
                all_local
            });
            for (idx, res) in per_worker.drain(..) {
                outcomes[idx] = Some(res);
            }
        } else {
            for (idx, task) in tasks.iter().enumerate() {
                outcomes[idx] = Some(run_task(task));
            }
        }

        let mut iter = outcomes.into_iter().enumerate();
        let mut best = iter
            .next()
            .and_then(|(_, o)| o)
            .expect("seed_ols task result")?;
        for (idx, opt_res) in iter {
            let cand = opt_res.expect("ortho search task result")?;
            if idx == sym_task_idx {
                if cand.0.is_finite() && cand.0 <= best.0 * SYM_TIE_REL_MARGIN {
                    best = cand;
                }
            } else if cand.0 < best.0 {
                best = cand;
            }
        }
        Ok(best)
    }

    #[cfg(target_arch = "wasm32")]
    {
        let mut best = ssbroyden_search_orthogonal_weights(
            ctx,
            lin_tgt_lr,
            lanes,
            (seed_ols_l, seed_ols_r),
            &all_mask,
            24,
        )?;
        let other_cand =
            ssbroyden_search_orthogonal_weights(ctx, lin_tgt_lr, lanes, other_ols, &all_mask, 24)?;
        if other_cand.0 < best.0 {
            best = other_cand;
        }
        let from_zero = ssbroyden_search_orthogonal_weights(
            ctx,
            lin_tgt_lr,
            lanes,
            (&zero_w, &zero_w),
            &all_mask,
            24,
        )?;
        if from_zero.0 < best.0 {
            best = from_zero;
        }
        if has_init {
            let from_init = ssbroyden_search_orthogonal_weights(
                ctx,
                lin_tgt_lr,
                lanes,
                (&init_w_l, &init_w_r),
                &all_mask,
                24,
            )?;
            if from_init.0 < best.0 {
                best = from_init;
            }
        }
        let sym_cand = ssbroyden_search_symmetric_weights(ctx, lin_tgt_lr, lanes, &sym_seed, 24)?;
        if sym_cand.0.is_finite() && sym_cand.0 <= best.0 * SYM_TIE_REL_MARGIN {
            best = sym_cand;
        }
        for k in 0..k_len {
            let mut mask = vec![false; k_len];
            mask[k] = true;
            let sl = solve_channel_lanes_ols_weighted(
                &lanes[k..=k],
                lin_tgt_lr.0,
                &ctx.pairs.target_l[..n],
                ctx.warmup,
                false,
                Some(&env_wt_l),
            );
            let sr = solve_channel_lanes_ols_weighted(
                &lanes[k..=k],
                lin_tgt_lr.1,
                &ctx.pairs.target_r[..n],
                ctx.warmup,
                true,
                Some(&env_wt_r),
            );
            let mut s_wl = vec![0.0; k_len];
            let mut s_wr = vec![0.0; k_len];
            s_wl[k] = sl[0];
            s_wr[k] = sr[0];
            let single = ssbroyden_search_orthogonal_weights(
                ctx,
                lin_tgt_lr,
                lanes,
                (&s_wl, &s_wr),
                &mask,
                12,
            )?;
            if single.0 < best.0 {
                best = single;
            }
        }
        Ok(best)
    }
}
