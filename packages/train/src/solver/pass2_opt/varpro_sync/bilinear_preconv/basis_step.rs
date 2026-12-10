//! Basis extraction, joint `uplo='U'` pre-conv + direct Cholesky step, and bilinear gauge
//! normalization helpers for [`super`].

use crate::error::TrainError;
use crate::gpu::abi::FEATURE_VEC4_STRIDE;

use super::super::super::super::model::cascade::{downsample_lane_2x_f64, sanitize_unit_f64};
use super::super::super::super::model::{SonaModelF64, TierReadoutPrefixF64};
use super::super::super::eval::Pass2EvalBuffers;
use super::super::basis::{
    CORE_EVEN_VEFF_EXTRA_RIDGE_REL, CORE_PRE_ODD_EXTRA_RIDGE_REL, project_direct_s2_within_6db,
    solve_ls_column_system_with_tail_ridge,
};
use super::super::{VarProSyncCtx, materialize_tier_view};

const MAX_GAUGE_PRECONV_ABS: f64 = 2.0;

pub(super) struct ChannelPreconvStepSol {
    pub pre_u: f64,
    pub pre_hp: f64,
    pub pre_w_ro: Vec<[f64; 3]>,
    pub dir_u: f64,
    pub dir_hp: f64,
    pub dir_w_ro: Vec<[f64; 3]>,
}

pub(super) struct CachedChannelBasis1x {
    pub ux_1x: Vec<f64>,
    pub hp_1x: Vec<f64>,
    pub core_1x: Vec<[Vec<f64>; 3]>,
}

pub(super) struct JointPreconvSolveSpec<'a> {
    pub ctx: &'a VarProSyncCtx<'a>,
    pub view: &'a SonaModelF64,
    pub basis: &'a CachedChannelBasis1x,
    pub eff_fir: &'a [f64],
    pub sw_f32: &'a [f32],
    pub tgts_f32: &'a [f32],
    pub w_eff: usize,
    pub n_eff: usize,
    pub dry_mix: f64,
    pub q_count: usize,
    pub is_right: bool,
    pub include_pre_u_hp: bool,
    pub include_dir_core: bool,
}

pub(super) fn has_active_core_nonlinearity(
    view: &SonaModelF64,
    buf: &Pass2EvalBuffers,
    q_count: usize,
) -> bool {
    let nl_active = view.core_quads[..q_count].iter().any(|q| {
        q.adaa_drive.iter().any(|&d| d.abs() > 1.0e-6)
            || q.lru_kappa.iter().any(|&k| k.abs() > 1.0e-6)
            || q.wavefolder_mix.iter().any(|&w| w.abs() > 1.0e-6)
            || q.glu_mix.iter().any(|&g| g.abs() > 1.0e-6)
    });
    if !nl_active {
        return false;
    }
    let n_core = if buf.os2x {
        buf.core_ux_l.len()
    } else {
        buf.ux_l.len()
    };
    let mut energy = 0.0_f64;
    for q in 0..q_count {
        for t in 0..n_core {
            let fbase = (q * n_core + t) * FEATURE_VEC4_STRIDE;
            for slot in 0..FEATURE_VEC4_STRIDE {
                let v = buf.cascade.feature_outputs[fbase + slot];
                energy += f64::from(v[0]) * f64::from(v[0])
                    + f64::from(v[1]) * f64::from(v[1])
                    + f64::from(v[2]) * f64::from(v[2])
                    + f64::from(v[3]) * f64::from(v[3]);
                if energy > 1.0e-12 {
                    return true;
                }
            }
        }
    }
    false
}

pub(super) fn extract_channel_basis_1x(
    buf: &Pass2EvalBuffers,
    q_count: usize,
    is_right: bool,
) -> CachedChannelBasis1x {
    let ch = usize::from(is_right);
    let to_1x = |sig: &[f64]| -> Vec<f64> {
        if buf.os2x {
            downsample_lane_2x_f64(sig)
        } else {
            sig.to_vec()
        }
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
    let n_core = c_ux.len();
    let n_rows = q_count * 4;
    let mut lane_core = vec![0.0_f64; n_core];
    let mut core_1x = Vec::with_capacity(n_rows);
    for row in 0..n_rows {
        let q = row / 4;
        let lane = row % 4;
        let mut cols: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (slot_idx, slot_pair) in [2_usize, 4, 0].into_iter().enumerate() {
            let slot = slot_pair + ch;
            for t in 0..n_core {
                let fbase = (q * n_core + t) * FEATURE_VEC4_STRIDE;
                lane_core[t] = f64::from(buf.cascade.feature_outputs[fbase + slot][lane]);
            }
            cols[slot_idx] = to_1x(&lane_core);
        }
        core_1x.push(cols);
    }
    CachedChannelBasis1x {
        ux_1x: to_1x(c_ux),
        hp_1x: to_1x(c_hp),
        core_1x,
    }
}

fn push_convolved_col(
    feats: &mut Vec<f32>,
    anchors: &mut Vec<(usize, f64)>,
    sig_1x: &[f64],
    fir: &[f64],
    spec: (usize, usize, f64, f64),
    sw_f32: &[f32],
) {
    let (w_eff, n_eff, dry_mix, old_anchor) = spec;
    let col_idx = anchors.len();
    let fir_len = fir.len();
    for t in w_eff..n_eff {
        let mut acc = 0.0_f64;
        let k_max = fir_len.min(t + 1);
        for k in 0..k_max {
            acc += fir[k] * sig_1x[t - k];
        }
        feats.push(((dry_mix * acc) as f32) * sw_f32[t - w_eff]);
    }
    anchors.push((col_idx, old_anchor));
}

fn push_direct_col(
    feats: &mut Vec<f32>,
    anchors: &mut Vec<(usize, f64)>,
    sig_1x: &[f64],
    spec: (usize, usize, f64, f64),
    sw_f32: &[f32],
) {
    let (w_eff, n_eff, dry_mix, old_anchor) = spec;
    let col_idx = anchors.len();
    for t in w_eff..n_eff {
        feats.push(((dry_mix * sig_1x[t]) as f32) * sw_f32[t - w_eff]);
    }
    anchors.push((col_idx, old_anchor));
}

pub(super) fn solve_channel_joint_preconv_and_direct(
    spec: &JointPreconvSolveSpec<'_>,
) -> Result<ChannelPreconvStepSol, TrainError> {
    let ch = usize::from(spec.is_right);
    let m = spec.n_eff - spec.w_eff;
    let lite_rows = (spec.q_count.min(4)) * 4;
    let n_rows = spec.q_count * 4;
    let quad_nl = |q: usize| -> bool {
        let cq = &spec.view.core_quads[q];
        cq.adaa_drive.iter().any(|&d| d.abs() > 1.0e-6)
            || cq.lru_kappa.iter().any(|&k| k.abs() > 1.0e-6)
            || cq.wavefolder_mix.iter().any(|&w| w.abs() > 1.0e-6)
            || cq.glu_mix.iter().any(|&g| g.abs() > 1.0e-6)
            || cq.lin_mix.iter().any(|&l| l.abs() > 1.0e-6)
    };
    let active_pre_rows: Vec<usize> = (0..lite_rows).filter(|&r| quad_nl(r / 4)).collect();
    let u_hp_cols = if spec.include_pre_u_hp { 2 } else { 0 };
    let pre_dim = u_hp_cols + 3 * active_pre_rows.len();
    let dir_dim = 2 + if spec.include_dir_core { 3 * n_rows } else { 0 };
    let total_dim = pre_dim + dir_dim;
    let mut feats = Vec::with_capacity(m * total_dim);
    let mut anchors = Vec::with_capacity(total_dim);

    if spec.include_pre_u_hp {
        push_convolved_col(
            &mut feats,
            &mut anchors,
            &spec.basis.ux_1x,
            spec.eff_fir,
            (
                spec.w_eff,
                spec.n_eff,
                spec.dry_mix,
                spec.view.pre_conv_u_gain[ch],
            ),
            spec.sw_f32,
        );
        push_convolved_col(
            &mut feats,
            &mut anchors,
            &spec.basis.hp_1x,
            spec.eff_fir,
            (
                spec.w_eff,
                spec.n_eff,
                spec.dry_mix,
                spec.view.pre_conv_hp_gain[ch],
            ),
            spec.sw_f32,
        );
    }
    for &row in &active_pre_rows {
        for (slot_idx, col_off) in [0_usize, 2, 4].into_iter().enumerate() {
            push_convolved_col(
                &mut feats,
                &mut anchors,
                &spec.basis.core_1x[row][slot_idx],
                spec.eff_fir,
                (
                    spec.w_eff,
                    spec.n_eff,
                    spec.dry_mix,
                    spec.view.w_ro[row][col_off + ch],
                ),
                spec.sw_f32,
            );
        }
    }

    push_direct_col(
        &mut feats,
        &mut anchors,
        &spec.basis.ux_1x,
        (
            spec.w_eff,
            spec.n_eff,
            spec.dry_mix,
            spec.view.direct_s2_u_gain[ch],
        ),
        spec.sw_f32,
    );
    push_direct_col(
        &mut feats,
        &mut anchors,
        &spec.basis.hp_1x,
        (
            spec.w_eff,
            spec.n_eff,
            spec.dry_mix,
            spec.view.direct_s2_hp_gain[ch],
        ),
        spec.sw_f32,
    );
    if spec.include_dir_core {
        for row in 0..n_rows {
            for (slot_idx, col_off) in [6_usize, 8, 10].into_iter().enumerate() {
                push_direct_col(
                    &mut feats,
                    &mut anchors,
                    &spec.basis.core_1x[row][slot_idx],
                    (
                        spec.w_eff,
                        spec.n_eff,
                        spec.dry_mix,
                        spec.view.w_ro[row][col_off + ch],
                    ),
                    spec.sw_f32,
                );
            }
        }
    }

    let mut col_extra_rel = vec![0.0_f64; total_dim];
    for (idx, c) in (u_hp_cols..pre_dim).enumerate() {
        col_extra_rel[c] = if idx % 3 == 0 {
            CORE_PRE_ODD_EXTRA_RIDGE_REL
        } else {
            CORE_EVEN_VEFF_EXTRA_RIDGE_REL
        };
    }
    if spec.include_dir_core {
        for (idx, c) in ((pre_dim + 2)..total_dim).enumerate() {
            col_extra_rel[c] = if idx % 3 == 0 {
                CORE_PRE_ODD_EXTRA_RIDGE_REL
            } else {
                CORE_EVEN_VEFF_EXTRA_RIDGE_REL
            };
        }
    }

    let sol = solve_ls_column_system_with_tail_ridge(
        spec.ctx.runner,
        &feats,
        spec.tgts_f32,
        &anchors,
        &col_extra_rel,
        m,
        total_dim,
    )?;

    let (pre_u, pre_hp) = if spec.include_pre_u_hp {
        (
            sanitize_unit_f64(sol[0], -8.0, 8.0, spec.view.pre_conv_u_gain[ch]),
            sanitize_unit_f64(sol[1], -8.0, 8.0, spec.view.pre_conv_hp_gain[ch]),
        )
    } else {
        (0.0, 0.0)
    };
    let mut pre_w_ro = vec![[0.0; 3]; lite_rows];
    for (idx, &row) in active_pre_rows.iter().enumerate() {
        let off = u_hp_cols + idx * 3;
        pre_w_ro[row] = [
            sanitize_unit_f64(sol[off], -8.0, 8.0, spec.view.w_ro[row][ch]),
            sanitize_unit_f64(sol[off + 1], -8.0, 8.0, spec.view.w_ro[row][2 + ch]),
            sanitize_unit_f64(sol[off + 2], -8.0, 8.0, spec.view.w_ro[row][4 + ch]),
        ];
    }

    let mut dir_u = sanitize_unit_f64(sol[pre_dim], -8.0, 8.0, spec.view.direct_s2_u_gain[ch]);
    let mut dir_hp =
        sanitize_unit_f64(sol[pre_dim + 1], -8.0, 8.0, spec.view.direct_s2_hp_gain[ch]);
    project_direct_s2_within_6db(
        &mut dir_u,
        &mut dir_hp,
        spec.view.ro_pole_48k,
        spec.view.sample_rate_hz,
    );
    let mut dir_w_ro = Vec::with_capacity(n_rows);
    if spec.include_dir_core {
        for row in 0..n_rows {
            let off = pre_dim + 2 + row * 3;
            dir_w_ro.push([
                sanitize_unit_f64(sol[off], -8.0, 8.0, spec.view.w_ro[row][6 + ch]),
                sanitize_unit_f64(sol[off + 1], -8.0, 8.0, spec.view.w_ro[row][8 + ch]),
                sanitize_unit_f64(sol[off + 2], -8.0, 8.0, spec.view.w_ro[row][10 + ch]),
            ]);
        }
    } else {
        dir_w_ro.resize(n_rows, [0.0; 3]);
    }

    Ok(ChannelPreconvStepSol {
        pre_u,
        pre_hp,
        pre_w_ro,
        dir_u,
        dir_hp,
        dir_w_ro,
    })
}

pub(super) fn ensure_tier_override(
    model: &mut SonaModelF64,
    ti: usize,
) -> &mut TierReadoutPrefixF64 {
    if model.tier_overrides[ti].is_none() {
        model.tier_overrides[ti] = Some(Box::new(TierReadoutPrefixF64 {
            pre_conv_u_gain: model.pre_conv_u_gain,
            pre_conv_hp_gain: model.pre_conv_hp_gain,
            direct_s2_u_gain: model.direct_s2_u_gain,
            direct_s2_hp_gain: model.direct_s2_hp_gain,
            w_ro: model.w_ro,
            fir_l: model.fir_l,
            fir_r: model.fir_r,
            kautz_b_gamma: core::array::from_fn(|k| model.kautz[k].b_gamma),
            kautz_c_re_l: core::array::from_fn(|k| model.kautz[k].c_re_l),
            kautz_c_im_l: core::array::from_fn(|k| model.kautz[k].c_im_l),
            kautz_c_re_r: core::array::from_fn(|k| model.kautz[k].c_re_r),
            kautz_c_im_r: core::array::from_fn(|k| model.kautz[k].c_im_r),
        }));
    }
    model.tier_overrides[ti]
        .as_deref_mut()
        .expect("tier_override initialized above")
}

pub(super) fn apply_preconv_step_with_gauge_norm(
    model: &mut SonaModelF64,
    sol_l: &ChannelPreconvStepSol,
    sol_r: &ChannelPreconvStepSol,
    ti: usize,
    active_fir: usize,
    q_count: usize,
    sync_top_level: bool,
) {
    let lite_rows = (q_count.min(4)) * 4;
    let n_rows = q_count * 4;
    let mut pre_u = [sol_l.pre_u, sol_r.pre_u];
    let mut pre_hp = [sol_l.pre_hp, sol_r.pre_hp];
    let mut max_abs = pre_u[0]
        .abs()
        .max(pre_u[1].abs())
        .max(pre_hp[0].abs())
        .max(pre_hp[1].abs());
    for row in 0..lite_rows {
        for &v in sol_l.pre_w_ro[row].iter().chain(&sol_r.pre_w_ro[row]) {
            max_abs = max_abs.max(v.abs());
        }
    }
    let scale = if max_abs > MAX_GAUGE_PRECONV_ABS {
        MAX_GAUGE_PRECONV_ABS / max_abs
    } else if max_abs > 1.0e-3 && max_abs < 1.0 {
        1.0 / max_abs
    } else {
        1.0
    };
    for v in pre_u.iter_mut().chain(&mut pre_hp) {
        *v *= scale;
    }

    let view = Box::new(materialize_tier_view(model, ti));
    let mut fir_l = view.fir_l;
    let mut fir_r = view.fir_r;
    if (scale - 1.0).abs() > 1.0e-12 {
        let inv_s = 1.0 / scale;
        for tap in fir_l[..active_fir]
            .iter_mut()
            .chain(&mut fir_r[..active_fir])
        {
            *tap = sanitize_unit_f64(*tap * inv_s, -16.0, 16.0, *tap);
        }
    }

    // `apply_readout_solution` copies `pre_conv_*` and `w_ro[..][0..6]` from top-level `model`
    // into `tier_overrides[ti]`, so set both top-level and `tier_overrides[ti]` consistently here.
    model.pre_conv_u_gain = pre_u;
    model.pre_conv_hp_gain = pre_hp;
    for row in 0..lite_rows {
        model.w_ro[row][0] = sol_l.pre_w_ro[row][0] * scale;
        model.w_ro[row][1] = sol_r.pre_w_ro[row][0] * scale;
        model.w_ro[row][2] = sol_l.pre_w_ro[row][1] * scale;
        model.w_ro[row][3] = sol_r.pre_w_ro[row][1] * scale;
        model.w_ro[row][4] = sol_l.pre_w_ro[row][2] * scale;
        model.w_ro[row][5] = sol_r.pre_w_ro[row][2] * scale;
    }

    let mut dir_u = [sol_l.dir_u, sol_r.dir_u];
    let mut dir_hp = [sol_l.dir_hp, sol_r.dir_hp];
    for c in 0..2 {
        project_direct_s2_within_6db(
            &mut dir_u[c],
            &mut dir_hp[c],
            model.ro_pole_48k,
            model.sample_rate_hz,
        );
    }

    let pre_w_ro_snapshot: Vec<[f64; 6]> = (0..lite_rows)
        .map(|row| model.w_ro[row][0..6].try_into().expect("6 pre_conv cols"))
        .collect();
    let ovr = ensure_tier_override(model, ti);
    ovr.pre_conv_u_gain = pre_u;
    ovr.pre_conv_hp_gain = pre_hp;
    for (row, src) in pre_w_ro_snapshot.iter().enumerate() {
        ovr.w_ro[row][0..6].copy_from_slice(src);
    }
    ovr.direct_s2_u_gain = dir_u;
    ovr.direct_s2_hp_gain = dir_hp;
    for row in 0..n_rows {
        ovr.w_ro[row][6] = sol_l.dir_w_ro[row][0];
        ovr.w_ro[row][7] = sol_r.dir_w_ro[row][0];
        ovr.w_ro[row][8] = sol_l.dir_w_ro[row][1];
        ovr.w_ro[row][9] = sol_r.dir_w_ro[row][1];
        ovr.w_ro[row][10] = sol_l.dir_w_ro[row][2];
        ovr.w_ro[row][11] = sol_r.dir_w_ro[row][2];
    }
    ovr.fir_l[..active_fir].copy_from_slice(&fir_l[..active_fir]);
    ovr.fir_r[..active_fir].copy_from_slice(&fir_r[..active_fir]);
    if sync_top_level {
        let ovr_dir_u = ovr.direct_s2_u_gain;
        let ovr_dir_hp = ovr.direct_s2_hp_gain;
        let ovr_w_ro: Vec<[f64; 6]> = (0..n_rows)
            .map(|row| ovr.w_ro[row][6..12].try_into().expect("6 dir cols"))
            .collect();
        let ovr_fir_l = ovr.fir_l;
        let ovr_fir_r = ovr.fir_r;
        model.direct_s2_u_gain = ovr_dir_u;
        model.direct_s2_hp_gain = ovr_dir_hp;
        for (row, src) in ovr_w_ro.iter().enumerate() {
            model.w_ro[row][6..12].copy_from_slice(src);
        }
        model.fir_l[..active_fir].copy_from_slice(&ovr_fir_l[..active_fir]);
        model.fir_r[..active_fir].copy_from_slice(&ovr_fir_r[..active_fir]);
    }
}

pub(super) fn sync_sibling_tier_overrides_preconv(model: &mut SonaModelF64, lite_rows: usize) {
    let pre_u = model.pre_conv_u_gain;
    let pre_hp = model.pre_conv_hp_gain;
    let mut pre_rows = [[0.0_f64; 6]; 16];
    let rows = lite_rows.min(16);
    for (r, dst) in pre_rows[..rows].iter_mut().enumerate() {
        dst.copy_from_slice(&model.w_ro[r][0..6]);
    }
    for ovr in model.tier_overrides.iter_mut().flatten() {
        ovr.pre_conv_u_gain = pre_u;
        ovr.pre_conv_hp_gain = pre_hp;
        for (r, src) in pre_rows[..rows].iter().enumerate() {
            ovr.w_ro[r][0..6].copy_from_slice(src);
        }
    }
}

pub(super) fn restore_top_level_preconv(
    model: &mut SonaModelF64,
    src: &SonaModelF64,
    lite_rows: usize,
) {
    model.pre_conv_u_gain = src.pre_conv_u_gain;
    model.pre_conv_hp_gain = src.pre_conv_hp_gain;
    for row in 0..lite_rows {
        model.w_ro[row][0..6].copy_from_slice(&src.w_ro[row][0..6]);
    }
}
