//! Stationary + causal-trajectory-settled V-fold observation pool and submodular Key-Query
//! `z_head`-leverage × residual cross-attention selection for upper-strip readouts (`ADR-0030`,
//! `REQ-5.3`, `REQ-5.5`, `REQ-5.6`, `ref[train.pipeline.offline-attention]`).

use dnam_vm::SonaVm;
use dnam_vm::bin::{AFARS_Z_HEAD_DIM, DnamBinView};
use dnam_vm::math::DefaultMathBackend;

use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::solver::eval::CORE_PDC_LIVE_2X;
use crate::solver::varpro::SonaV5BasisMatrix;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::super::super::attention::{
    LEVERAGE_ATTENTION_MAX_DIM, LeverageAttentionCandidate, MAX_MODULATED_OBSERVATIONS,
    select_z_head_leverage_observations,
};
use super::super::super::stem::{AfarsControlMeta, AfarsControlStem};
use super::super::{VmSettingSpec, eval_vm_at_setting};
use super::{MUTED_STEM_RMS_LIN, ModulatedUpperStripContext, eval_frozen_z_and_slot31, stem_rms};

const MIN_SWEEP_WINDOW_FRAMES: usize = 1_024;
const SILENT_DRY_SWEEP_RMS_THRESHOLD: f64 = 5.0e-4;
const LEVERAGE_LAMBDA_0: f64 = 1.0e-3;
const LEVERAGE_EPS_R: f64 = 1.0e-2;
const LEVERAGE_TAU_WEIGHT: f64 = 0.50;

/// One selected upper-strip readout regression sample (`[1, z_head]` or `[z_head]` -> `w_hat`).
pub(super) struct ModulatedReadoutSample {
    pub(super) z_head: [f64; AFARS_Z_HEAD_DIM],
    pub(super) weight: f64,
    pub(super) w_hat_l: Vec<f64>,
    pub(super) w_hat_r: Vec<f64>,
}

/// Builds the regularized `d_new x d_new` `uplo='U'` Gram matrix on `phi` over `[seg_st..seg_end)`.
pub(super) fn build_upper_strip_slice_gram(
    phi: &SonaV5BasisMatrix,
    col_indices: &[usize],
    seg_st: usize,
    seg_end: usize,
    ridge_rel: f64,
    use_r: bool,
) -> Option<Vec<f64>> {
    let d_new = col_indices.len();
    if d_new == 0 || seg_end <= seg_st + 64 || seg_end > phi.num_frames {
        return None;
    }
    let mut g = vec![0.0_f64; uplo_u_packed_len(d_new)];
    for c in 0..d_new {
        let col_c = if use_r {
            &phi.col_r(col_indices[c])[seg_st..seg_end]
        } else {
            &phi.col_l(col_indices[c])[seg_st..seg_end]
        };
        for r in 0..=c {
            let col_r = if use_r {
                &phi.col_r(col_indices[r])[seg_st..seg_end]
            } else {
                &phi.col_l(col_indices[r])[seg_st..seg_end]
            };
            let dot: f64 = col_r.iter().zip(col_c).map(|(&a, &b)| a * b).sum();
            g[uplo_u_index(r, c)] = dot;
        }
    }
    let mut max_diag = 0.0_f64;
    for j in 0..d_new {
        max_diag = max_diag.max(g[uplo_u_index(j, j)]);
    }
    if max_diag <= 1.0e-12 {
        return None;
    }
    let ridge_phi = (max_diag * ridge_rel.max(1.0e-5)).max(1.0e-8);
    for j in 0..d_new {
        g[uplo_u_index(j, j)] += ridge_phi;
    }
    Some(g)
}

/// Deterministically chooses the canonical dry-waveform reference stem (order-invariant across
/// `stems` permutations), extending to the longest enabled stem sharing `ReferencePivot`'s dry
/// prefix so a single `Phi_new` extraction spans both `ReferencePivot` and longer V-fold sweeps.
pub(super) fn select_canonical_reference_stem<'a>(
    stems: &'a [AfarsControlStem<'a>],
) -> Option<&'a AfarsControlStem<'a>> {
    let pivot = stems
        .iter()
        .filter(|s| s.enabled && !s.is_sweep && s.is_reference_pivot)
        .min_by_key(|s| s.stem_index);
    let anchor = pivot.or_else(|| {
        stems
            .iter()
            .filter(|s| s.enabled && !s.is_sweep)
            .min_by_key(|s| s.stem_index)
    })?;
    let n_anc = anchor.aligned_len();
    if n_anc == 0 {
        return Some(anchor);
    }
    let mid = n_anc / 2;
    let mut best = anchor;
    for s in stems.iter().filter(|s| s.enabled) {
        let ns = s.aligned_len();
        if ns < n_anc {
            continue;
        }
        let shares_prefix = s.dry_l[0] == anchor.dry_l[0]
            && s.dry_l[mid] == anchor.dry_l[mid]
            && s.dry_l[n_anc - 1] == anchor.dry_l[n_anc - 1];
        if !shares_prefix {
            continue;
        }
        let best_len = best.aligned_len();
        if ns > best_len || (ns == best_len && s.stem_index < best.stem_index) {
            best = s;
        }
    }
    Some(best)
}

fn fill_control_pairs(
    meta: &AfarsControlMeta,
    switch_opts: &[u8; 16],
    u_norm: &[f32; 16],
    pairs: &mut [(usize, f32); 16],
) -> usize {
    let p = meta.num_controls.min(16);
    for (c, slot) in pairs.iter_mut().enumerate().take(p) {
        let val = if meta.is_switch(c) {
            f32::from(switch_opts[c])
        } else if let Some(desc) = meta.descriptors.get(c) {
            let scale = desc.scale_norm.get();
            let offset = desc.offset_norm.get();
            if scale.abs() > 1.0e-9 {
                (u_norm[c] - offset) / scale
            } else {
                desc.default_val.get()
            }
        } else {
            u_norm[c]
        };
        *slot = (c, val);
    }
    p
}

/// Evaluates `prev_view` in ONE continuous causal pass across a V-fold sweep stem (`0..n_sw`),
/// latching each sweep window's `(switch_opts, u_norm)` via `vm.set_controls_batch` without
/// resetting recursive DSP state (`delta_pdc`-aligned in `Master 4x`).
fn eval_vm_sweep_trajectory_single_pass(
    prev_view: &DnamBinView<'_>,
    master_mode: bool,
    ctx: &ModulatedUpperStripContext<'_>,
    stem: &AfarsControlStem<'_>,
    n_sw: usize,
) -> Option<(Vec<f64>, Vec<f64>)> {
    if n_sw < 256 || stem.sweep_windows.is_empty() {
        return None;
    }
    let mut vm = SonaVm::<DefaultMathBackend>::from_view_owned(
        prev_view,
        ctx.prev_tier,
        ctx.cfg.sample_rate_hz as f32,
        master_mode,
    )
    .ok()?;
    let pdc = vm.get_latency_samples();
    let delta_pdc = if master_mode && pdc >= CORE_PDC_LIVE_2X {
        pdc - CORE_PDC_LIVE_2X
    } else {
        0
    };
    let n_pad = n_sw + delta_pdc;
    let mut in_l = Vec::with_capacity(n_pad);
    let mut in_r = Vec::with_capacity(n_pad);
    in_l.extend(stem.dry_l[..n_sw].iter().map(|&v| v as f32));
    if ctx.cfg.is_stereo {
        in_r.extend(stem.dry_r[..n_sw].iter().map(|&v| v as f32));
    } else {
        in_r.extend_from_slice(&in_l);
    }
    in_l.resize(n_pad, 0.0);
    in_r.resize(n_pad, 0.0);
    let mut out_l = vec![0.0_f32; n_pad];
    let mut out_r = vec![0.0_f32; n_pad];

    let mut ordered_wins: Vec<usize> = (0..stem.sweep_windows.len()).collect();
    ordered_wins.sort_by_key(|&i| {
        (
            stem.sweep_windows[i].start_frame,
            stem.sweep_windows[i].end_frame,
        )
    });

    let mut pairs = [(0_usize, 0.0_f32); 16];
    let first_w = &stem.sweep_windows[ordered_wins[0]];
    let p_cnt = fill_control_pairs(ctx.meta, &first_w.switch_opts, &first_w.u_norm, &mut pairs);
    if p_cnt > 0 {
        vm.set_controls_batch(&pairs[..p_cnt]).ok()?;
    }

    let mut cursor = 0_usize;
    for &wi in &ordered_wins {
        let win = &stem.sweep_windows[wi];
        let st = win.start_frame.min(n_pad);
        let en = win.end_frame.min(n_pad);
        if st > cursor {
            vm.process_block(
                &in_l[cursor..st],
                &in_r[cursor..st],
                &mut out_l[cursor..st],
                &mut out_r[cursor..st],
            )
            .ok()?;
            cursor = st;
        }
        let p = fill_control_pairs(ctx.meta, &win.switch_opts, &win.u_norm, &mut pairs);
        if p > 0 {
            vm.set_controls_batch(&pairs[..p]).ok()?;
        }
        if en > cursor {
            vm.process_block(
                &in_l[cursor..en],
                &in_r[cursor..en],
                &mut out_l[cursor..en],
                &mut out_r[cursor..en],
            )
            .ok()?;
            cursor = en;
        }
    }
    if cursor < n_pad {
        vm.process_block(
            &in_l[cursor..n_pad],
            &in_r[cursor..n_pad],
            &mut out_l[cursor..n_pad],
            &mut out_r[cursor..n_pad],
        )
        .ok()?;
    }

    let yl: Vec<f64> = out_l[delta_pdc..delta_pdc + n_sw]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let yr: Vec<f64> = out_r[delta_pdc..delta_pdc + n_sw]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    Some((yl, yr))
}

fn diff_rms(tl: &[f64], tr: &[f64], yl: &[f64], yr: &[f64], is_stereo: bool) -> f64 {
    let n = tl.len().min(tr.len()).min(yl.len()).min(yr.len());
    if n == 0 {
        return 0.0;
    }
    let mut e = 0.0_f64;
    for i in 0..n {
        let dl = tl[i] - yl[i];
        e += dl * dl;
        if is_stereo {
            let dr = tr[i] - yr[i];
            e += dr * dr;
        }
    }
    let denom = if is_stereo {
        2.0 * (n as f64)
    } else {
        n as f64
    };
    (e / denom).sqrt()
}

struct RawObsCandidate<'a> {
    stem: &'a AfarsControlStem<'a>,
    switch_opts: [u8; 16],
    u_norm: [f32; 16],
    z_head: [f64; AFARS_Z_HEAD_DIM],
    g_lr: [f64; 2],
    seg_st: usize,
    seg_end: usize,
    is_muted: bool,
    is_default_pose: bool,
    is_reference_pivot: bool,
    base_weight: f64,
    salience: f64,
    tie_id: (u16, usize),
    sweep_traj_idx: Option<usize>,
}

/// Collects all stationary (including shorter `n_s < t_end`) and causal-trajectory-settled V-fold
/// sweep observations sharing `dl_ref`, selects `<= 16` observations via permutation-invariant
/// Key-Query `z_head`-leverage × residual cross-attention, and solves their upper-strip readouts.
#[allow(clippy::too_many_arguments)]
pub(super) fn collect_and_select_modulated_readout_samples(
    phi: &SonaV5BasisMatrix,
    col_indices: &[usize],
    dl_ref: &[f64],
    dr_ref: &[f64],
    n_ref: usize,
    w: usize,
    t_start: usize,
    t_end: usize,
    delta_pdc: usize,
    master_mode: bool,
    prev_view: &DnamBinView<'_>,
    ctx: &ModulatedUpperStripContext<'_>,
    gram_l: &[f64],
    gram_r: Option<&[f64]>,
) -> Option<(Vec<ModulatedReadoutSample>, bool)> {
    let d_new = col_indices.len();
    let mut raw_cands: Vec<RawObsCandidate<'_>> = Vec::new();
    let mut sweep_trajs: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    let mut default_is_muted = false;

    let lookup_stem_salience = |stem_index: u16| -> Option<f64> {
        ctx.stem_salience
            .iter()
            .find(|&&(idx, _)| idx == stem_index)
            .map(|&(_, s)| s.max(0.0))
    };

    // Canonicalize iteration order by stem_index so pool construction is strictly order-invariant.
    let mut enabled_stems: Vec<&AfarsControlStem<'_>> =
        ctx.stems.iter().filter(|s| s.enabled).collect();
    enabled_stems.sort_by_key(|s| s.stem_index);

    for stem in enabled_stems {
        if !stem.is_sweep {
            let n_s = stem.aligned_len().min(n_ref).min(phi.num_frames);
            if n_s <= w + delta_pdc + 128 {
                continue;
            }
            let seg_st = t_start;
            let seg_end = n_s;
            let mid = (seg_st + seg_end) / 2;
            let same_dry = stem.dry_l[seg_st] == dl_ref[seg_st]
                && stem.dry_l[mid] == dl_ref[mid]
                && stem.dry_l[seg_end - 1] == dl_ref[seg_end - 1];
            if !same_dry {
                continue;
            }
            let tl = &stem.target_l[..seg_end];
            let tr = if ctx.cfg.is_stereo {
                &stem.target_r[..seg_end]
            } else {
                tl
            };
            let (z_head, g_lr) =
                eval_frozen_z_and_slot31(ctx.saved_cb, &stem.switch_opts, &stem.u_norm);
            let rms = stem_rms(&tl[w..seg_end], &tr[w..seg_end], ctx.cfg.is_stereo);
            let is_muted = rms < MUTED_STEM_RMS_LIN;
            let is_def = ctx
                .meta
                .moved_controls_from_default(&stem.switch_opts, &stem.u_norm)
                .is_empty();
            if is_def && is_muted {
                default_is_muted = true;
            }
            let base_weight = if is_def && is_muted {
                4.0
            } else if stem.is_reference_pivot {
                2.0
            } else {
                stem.stem_weight.clamp(0.25, 2.0)
            };
            let salience = if is_muted {
                0.0
            } else {
                lookup_stem_salience(stem.stem_index).unwrap_or(1.0)
            };
            raw_cands.push(RawObsCandidate {
                stem,
                switch_opts: stem.switch_opts,
                u_norm: stem.u_norm,
                z_head,
                g_lr,
                seg_st,
                seg_end,
                is_muted,
                is_default_pose: is_def,
                is_reference_pivot: stem.is_reference_pivot,
                base_weight,
                salience,
                tie_id: (stem.stem_index, 0),
                sweep_traj_idx: None,
            });
            continue;
        }

        // V-fold sweep stem: run `prev_view` ONCE with causal control trajectory, then slice
        // settled windows (`en - st >= 1024`, leading `35%` skip) directly against `Phi_new`.
        let n_sw = stem.aligned_len().min(n_ref).min(phi.num_frames);
        if n_sw < MIN_SWEEP_WINDOW_FRAMES || stem.sweep_windows.is_empty() {
            continue;
        }
        let Some((yp_l, yp_r)) =
            eval_vm_sweep_trajectory_single_pass(prev_view, master_mode, ctx, stem, n_sw)
        else {
            continue;
        };
        let traj_idx = sweep_trajs.len();
        let mut added_win = false;

        for (win_ord, win) in stem.sweep_windows.iter().enumerate() {
            let st = win.start_frame.min(n_sw);
            let en = win.end_frame.min(n_sw);
            let span = en.saturating_sub(st);
            if span < MIN_SWEEP_WINDOW_FRAMES {
                continue;
            }
            let settle = (span * 35) / 100;
            let seg_st = (st + settle).max(delta_pdc);
            let seg_end = en;
            if seg_end <= seg_st + 128 || seg_end > phi.num_frames {
                continue;
            }
            let mid = (seg_st + seg_end) / 2;
            let same_dry = stem.dry_l[seg_st] == dl_ref[seg_st]
                && stem.dry_l[mid] == dl_ref[mid]
                && stem.dry_l[seg_end - 1] == dl_ref[seg_end - 1];
            if !same_dry {
                continue;
            }
            let dl_seg = &stem.dry_l[seg_st..seg_end];
            let dr_seg = if ctx.cfg.is_stereo {
                &stem.dry_r[seg_st..seg_end]
            } else {
                dl_seg
            };
            if stem_rms(dl_seg, dr_seg, ctx.cfg.is_stereo) < SILENT_DRY_SWEEP_RMS_THRESHOLD {
                continue;
            }
            let tl_seg = &stem.target_l[seg_st..seg_end];
            let tr_seg = if ctx.cfg.is_stereo {
                &stem.target_r[seg_st..seg_end]
            } else {
                tl_seg
            };
            let (z_head, g_lr) =
                eval_frozen_z_and_slot31(ctx.saved_cb, &win.switch_opts, &win.u_norm);
            let rms = stem_rms(tl_seg, tr_seg, ctx.cfg.is_stereo);
            let is_muted = rms < MUTED_STEM_RMS_LIN;
            let is_def = ctx
                .meta
                .moved_controls_from_default(&win.switch_opts, &win.u_norm)
                .is_empty();
            if is_def && is_muted {
                default_is_muted = true;
            }
            let base_weight = if is_def && is_muted {
                4.0
            } else {
                (stem.stem_weight * win.weight).clamp(0.25, 2.0)
            };
            let salience = if is_muted {
                0.0
            } else {
                let res_rms = diff_rms(
                    tl_seg,
                    tr_seg,
                    &yp_l[seg_st..seg_end],
                    &yp_r[seg_st..seg_end],
                    ctx.cfg.is_stereo,
                );
                (res_rms / rms.max(1.0e-4)).clamp(0.0, 4.0)
            };
            raw_cands.push(RawObsCandidate {
                stem,
                switch_opts: win.switch_opts,
                u_norm: win.u_norm,
                z_head,
                g_lr,
                seg_st,
                seg_end,
                is_muted,
                is_default_pose: is_def,
                is_reference_pivot: false,
                base_weight,
                salience,
                tie_id: (stem.stem_index, 1 + win_ord),
                sweep_traj_idx: Some(traj_idx),
            });
            added_win = true;
        }
        if added_win {
            sweep_trajs.push((yp_l, yp_r));
        }
    }

    if raw_cands.is_empty() {
        return None;
    }

    let d_z = if default_is_muted {
        AFARS_Z_HEAD_DIM
    } else {
        1 + AFARS_Z_HEAD_DIM
    };
    let lev_cands: Vec<LeverageAttentionCandidate> = raw_cands
        .iter()
        .map(|c| {
            let mut key = [0.0_f64; LEVERAGE_ATTENTION_MAX_DIM];
            if default_is_muted {
                key[..AFARS_Z_HEAD_DIM].copy_from_slice(&c.z_head);
            } else {
                key[0] = 1.0;
                key[1..1 + AFARS_Z_HEAD_DIM].copy_from_slice(&c.z_head);
            }
            let is_muted_default = c.is_default_pose && c.is_muted;
            LeverageAttentionCandidate {
                key,
                salience: c.salience,
                base_weight: c.base_weight,
                pinned: c.is_reference_pivot || is_muted_default,
                is_muted_default,
                is_reference_pivot: c.is_reference_pivot,
                tie_id: c.tie_id,
            }
        })
        .collect();

    let picked = select_z_head_leverage_observations(
        &lev_cands,
        d_z,
        MAX_MODULATED_OBSERVATIONS,
        LEVERAGE_LAMBDA_0,
        LEVERAGE_EPS_R,
        LEVERAGE_TAU_WEIGHT,
    );
    if picked.is_empty() {
        return None;
    }

    let mut samples = Vec::with_capacity(picked.len());
    for (cand_idx, attn_weight) in picked {
        let c = &raw_cands[cand_idx];
        if c.is_muted {
            samples.push(ModulatedReadoutSample {
                z_head: c.z_head,
                weight: attn_weight,
                w_hat_l: vec![0.0_f64; d_new],
                w_hat_r: vec![0.0_f64; d_new],
            });
            continue;
        }

        let own_yp: Option<(Vec<f64>, Vec<f64>)>;
        let (yp_l, yp_r): (&[f64], &[f64]) = if let Some(tidx) = c.sweep_traj_idx {
            (&sweep_trajs[tidx].0, &sweep_trajs[tidx].1)
        } else {
            let spec = VmSettingSpec {
                tier: ctx.prev_tier,
                sample_rate_hz: ctx.cfg.sample_rate_hz,
                master_mode,
                meta: ctx.meta,
                switch_opts: &c.switch_opts,
                u_norm: &c.u_norm,
            };
            let Some((yl, yr, _)) =
                eval_vm_at_setting(prev_view, &spec, &dl_ref[..c.seg_end], &dr_ref[..c.seg_end])
            else {
                continue;
            };
            own_yp = Some((yl, yr));
            let pair = own_yp.as_ref().expect("just set");
            (&pair.0, &pair.1)
        };

        let tl = &c.stem.target_l[..c.seg_end];
        let tr = if ctx.cfg.is_stereo {
            &c.stem.target_r[..c.seg_end]
        } else {
            tl
        };
        let inv_gl = 1.0 / c.g_lr[0].max(0.0625);
        let inv_gr = 1.0 / c.g_lr[1].max(0.0625);
        let mut rhs_l = vec![0.0_f64; d_new];
        let mut rhs_r = vec![0.0_f64; d_new];
        for (j, &col_idx) in col_indices.iter().enumerate() {
            let col_l = phi.col_l(col_idx);
            let col_r = phi.col_r(col_idx);
            let mut sum_l = 0.0_f64;
            let mut sum_r = 0.0_f64;
            for t in c.seg_st..c.seg_end {
                let src = t - delta_pdc;
                sum_l += col_l[t] * (tl[src] - yp_l[src]) * inv_gl;
                if ctx.cfg.is_stereo {
                    sum_r += col_r[t] * (tr[src] - yp_r[src]) * inv_gr;
                }
            }
            rhs_l[j] = sum_l;
            rhs_r[j] = if ctx.cfg.is_stereo { sum_r } else { sum_l };
        }

        let use_shared_gram = c.seg_st == t_start && c.seg_end == t_end;
        let local_gl;
        let g_l_ref: &[f64] = if use_shared_gram {
            gram_l
        } else {
            let Some(g) = build_upper_strip_slice_gram(
                phi,
                col_indices,
                c.seg_st,
                c.seg_end,
                ctx.cfg.ridge_rel,
                false,
            ) else {
                continue;
            };
            local_gl = g;
            &local_gl
        };
        let Ok(w_hat_l) = solve_uplo_u_cholesky(g_l_ref, &rhs_l, 0.0) else {
            continue;
        };
        let w_hat_r = if ctx.cfg.is_stereo {
            let local_gr;
            let g_r_ref: &[f64] = if use_shared_gram {
                gram_r.unwrap_or(gram_l)
            } else if !phi.mono_4lane {
                let Some(g) = build_upper_strip_slice_gram(
                    phi,
                    col_indices,
                    c.seg_st,
                    c.seg_end,
                    ctx.cfg.ridge_rel,
                    true,
                ) else {
                    continue;
                };
                local_gr = g;
                &local_gr
            } else {
                g_l_ref
            };
            match solve_uplo_u_cholesky(g_r_ref, &rhs_r, 0.0) {
                Ok(v) => v,
                Err(_) => continue,
            }
        } else {
            w_hat_l.clone()
        };
        samples.push(ModulatedReadoutSample {
            z_head: c.z_head,
            weight: attn_weight,
            w_hat_l,
            w_hat_r,
        });
    }

    if samples.is_empty() {
        None
    } else {
        Some((samples, default_is_muted))
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::Tier;
    use dnam_vm::bin::{
        AFARS_FLAG_ACTIVE, CONTROL_BUS_AFARS_MAGIC, ControlBusAfarsV5Wire,
        ControlClampDescriptorWire,
    };
    use dnam_vm::math::f32_to_fp16;
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::U16;

    use crate::solver::afars::stem::SweepWindowSlice;
    use crate::solver::booster::{seed_strip_staggered_m_and_d, set_strip_unity_passthrough};
    use crate::solver::model::{SonaV5ModelF64, encode_v5_model_to_dnam_bin};

    use super::super::super::AfarsTierBoostConfig;
    use super::super::solve_modulated_upper_strip_candidate;
    use super::*;

    #[test]
    fn test_obs_pool_vfold_sweeps_shorter_stems_and_0ulp_permutation() {
        let sr = 48_000.0;
        let n = 4_096;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.28 * (TAU * 210.0 * t).sin() + 0.22 * (TAU * 930.0 * t).cos()
            })
            .collect();

        let mut sw_desc = ControlClampDescriptorWire::new_zeroed();
        sw_desc.ctrl_kind = 1;
        sw_desc.active_options_mask = U16::new(0b11);
        let mut wire = ControlBusAfarsV5Wire::active_empty();
        wire.hdr.magic = CONTROL_BUS_AFARS_MAGIC;
        wire.hdr.flags = AFARS_FLAG_ACTIVE;
        wire.hdr.switch_ctrl_mask = U16::new(1);
        wire.hdr.num_sw_rows = 1;
        wire.sw_rows[0].match_mask = U16::new(1);
        wire.sw_rows[0].match_opts[0] = 1;
        wire.sw_z_head_fp16[0][0] = U16::new(f32_to_fp16(1.0));

        let mut base = SonaV5ModelF64::new(sr);
        base.oversample_factor = 2;
        base.controls = vec![sw_desc];
        *base.control_bus = wire;
        set_strip_unity_passthrough(&mut base.strips[0]);
        base.strips[0].w_ro_lr[0][16] = 0.5;
        base.strips[0].w_ro_lr[1][16] = 0.5;

        let mut truth = base.clone();
        set_strip_unity_passthrough(&mut truth.strips[1]);
        seed_strip_staggered_m_and_d(&mut truth.strips[1]);
        truth.strips[1].w_in_mid = [0.5, 0.35, 0.25, 0.2];
        truth.strips[1].w_ro_head[0][0][16] = 0.3;
        truth.strips[1].w_ro_head[0][1][16] = 0.3;
        let meta = AfarsControlMeta::from_descriptors(&base.controls);
        let truth_bin = encode_v5_model_to_dnam_bin(&truth, Tier::Full).unwrap();
        let truth_view = DnamBinView::parse(&truth_bin).unwrap();
        let (tl0, _, _) = eval_vm_at_setting(
            &truth_view,
            &VmSettingSpec {
                tier: Tier::Full,
                sample_rate_hz: sr,
                master_mode: false,
                meta: &meta,
                switch_opts: &[0; 16],
                u_norm: &[0.0; 16],
            },
            &dry,
            &dry,
        )
        .unwrap();
        let mut sw1 = [0_u8; 16];
        sw1[0] = 1;
        let (tl1, _, _) = eval_vm_at_setting(
            &truth_view,
            &VmSettingSpec {
                tier: Tier::Full,
                sample_rate_hz: sr,
                master_mode: false,
                meta: &meta,
                switch_opts: &sw1,
                u_norm: &[0.0; 16],
            },
            &dry,
            &dry,
        )
        .unwrap();

        let sweep_wins = [SweepWindowSlice {
            start_frame: 1_024,
            end_frame: 3_072,
            switch_opts: sw1,
            u_norm: [0.0; 16],
            weight: 1.0,
        }];
        let stems_fwd = [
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
                target_l: &tl0,
                target_r: &tl0,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 1,
                is_reference_pivot: false,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: sw1,
                u_norm: [0.0; 16],
                dry_l: &dry[..2_048],
                dry_r: &dry[..2_048],
                target_l: &tl1[..2_048],
                target_r: &tl1[..2_048],
                sweep_windows: &[],
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 2,
                is_reference_pivot: false,
                is_sweep: true,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: sw1,
                u_norm: [0.0; 16],
                dry_l: &dry,
                dry_r: &dry,
                target_l: &tl1,
                target_r: &tl1,
                sweep_windows: &sweep_wins,
                freeze_hold_window: None,
            },
        ];
        let stems_rev = [stems_fwd[2], stems_fwd[1], stems_fwd[0]];
        let cfg = AfarsTierBoostConfig {
            is_stereo: false,
            warmup_frames: 128,
            ..AfarsTierBoostConfig::default()
        };
        let mut cand_fwd = base.clone();
        set_strip_unity_passthrough(&mut cand_fwd.strips[1]);
        seed_strip_staggered_m_and_d(&mut cand_fwd.strips[1]);
        cand_fwd.strips[1].w_in_mid = [0.5, 0.35, 0.25, 0.2];
        let mut cand_rev = cand_fwd.clone();

        assert!(solve_modulated_upper_strip_candidate(
            &mut cand_fwd,
            &ModulatedUpperStripContext {
                locked_snapshot: &base,
                saved_cb: &wire,
                tier: Tier::Full,
                prev_tier: Tier::Lite,
                stems: &stems_fwd,
                meta: &meta,
                cfg: &cfg,
                use_master4x: false,
                stem_salience: &[(0, 0.2), (1, 1.5)],
            },
        ));
        assert!(solve_modulated_upper_strip_candidate(
            &mut cand_rev,
            &ModulatedUpperStripContext {
                locked_snapshot: &base,
                saved_cb: &wire,
                tier: Tier::Full,
                prev_tier: Tier::Lite,
                stems: &stems_rev,
                meta: &meta,
                cfg: &cfg,
                use_master4x: false,
                stem_salience: &[(0, 0.2), (1, 1.5)],
            },
        ));
        assert_eq!(cand_fwd.strips[1].w_ro_lr, cand_rev.strips[1].w_ro_lr);
        assert_eq!(cand_fwd.strips[1].w_ro_head, cand_rev.strips[1].w_ro_head);
        assert!(
            cand_fwd.strips[1].w_ro_head[0][0]
                .iter()
                .any(|&v| v.abs() > 0.05),
            "shorter stationary + V-fold sweep must populate w_ro_head[0]"
        );
    }
}
