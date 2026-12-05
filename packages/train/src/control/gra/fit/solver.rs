//! Single-tier `GRA` optimization loop: exact ridge linear head solve, Adam refinement
//! via `pullback_gra`, and `O(P+M)` BIBO hull certification.

mod head;

use crate::control::stability::StageTargetBounds;
use crate::error::TrainError;

use super::super::adjoint::{GraOutputsGrad, GraParamGrads, pullback_gra};
use super::super::bibo::{GraBiboReport, audit_gra_bibo_hull_12ch};
use super::super::forward::{GraOutputs, eval_gra_forward};
use super::super::model::{
    GRA_MAX_M, GRA_MAX_XI, GRA_OUT_DELTA_DIM, GraParams, GraTierProfile, PADE_DEN_MAX,
    PADE_DEN_MIN, TRUST_RAD_MAX, TRUST_RAD_MIN,
};
use super::GraFitConfig;
use super::seed::{
    calibrate_trust_radius_for_samples, enforce_bibo_hull_projection,
    init_input_and_swiglu_subspace, quantize_params_f32_mirror, sanitize_gra_params,
    seed_subspace_pade_num, seed_whitened_entmax_prototypes,
};
use super::weights::{RowSensitivityWeights, resolve_normalized_row_weights};
pub(super) use head::solve_dense_linear;
use head::{add_bibo_hull_penalty_grads, collect_active_target_rows, solve_linear_head_bibo_fista};

pub(super) struct GraTierDataset<'a> {
    pub xi_dim: usize,
    pub xi_rows: &'a [[f64; GRA_MAX_XI]],
    pub y_rows: &'a [[f64; GRA_OUT_DELTA_DIM]],
    pub w_rows: &'a [[f64; GRA_OUT_DELTA_DIM]],
    pub active_rows: &'a [usize],
    pub off_indices: &'a [usize],
}

const STAR_CENTER_NORM_SQ_EPS: f64 = 1.0e-18;
const PROTO_RIDGE_WEIGHT: f64 = 0.05;
const RAT_RIDGE_WEIGHT: f64 = 1.0e-7;
const DEFAULT_ANCHOR_MARGIN: f64 = 1.0;

fn eval_v_proto_weighted_mean_sq(
    params: &GraParams,
    active_rows: &[usize],
    row_mean_w: &[f64; GRA_OUT_DELTA_DIM],
) -> f64 {
    let (_, _, m, _) = params.profile.dims();
    let n_p = m.saturating_sub(1);
    if n_p == 0 || active_rows.is_empty() {
        return 0.0;
    }
    let w_sum: f64 = active_rows.iter().map(|&r| row_mean_w[r]).sum();
    if w_sum <= 1.0e-18 {
        return 0.0;
    }
    let sum: f64 = (1..m)
        .map(|k| {
            active_rows
                .iter()
                .map(|&r| row_mean_w[r] * params.v_proto[k][r].powi(2))
                .sum::<f64>()
        })
        .sum();
    sum / ((n_p as f64) * w_sum)
}

const _: () = assert!(DEFAULT_ANCHOR_MARGIN >= 1.0);

pub(super) fn fit_single_gra_tier(
    profile: GraTierProfile,
    xi_dim: usize,
    xi_rows: &[[f64; GRA_MAX_XI]],
    y_rows: &[[f64; GRA_OUT_DELTA_DIM]],
    row_weights: Option<&RowSensitivityWeights>,
    stage_bounds: &StageTargetBounds,
    cfg: GraFitConfig,
) -> Result<(GraParams, GraBiboReport, f64), TrainError> {
    let mut params = GraParams::zeros(profile, xi_dim);
    params.trust_radius = f64::from(
        cfg.trust_radius_mh
            .clamp(TRUST_RAD_MIN as f32, TRUST_RAD_MAX as f32),
    );
    params.anchor_margin = DEFAULT_ANCHOR_MARGIN;

    let active_rows = collect_active_target_rows(y_rows);
    if active_rows.is_empty() {
        let report = audit_gra_bibo_hull_12ch(&params, stage_bounds, [0.0; 4], [0.0; 4], [1.0; 4]);
        return Ok((params, report, 0.0));
    }

    let off_indices: Vec<usize> = xi_rows
        .iter()
        .enumerate()
        .filter_map(|(i, x)| {
            let sq: f64 = x[..xi_dim].iter().map(|v| v * v).sum();
            (sq > STAR_CENTER_NORM_SQ_EPS).then_some(i)
        })
        .collect();
    if off_indices.is_empty() {
        let report = audit_gra_bibo_hull_12ch(&params, stage_bounds, [0.0; 4], [0.0; 4], [1.0; 4]);
        return Ok((params, report, 0.0));
    }

    let w_rows = resolve_normalized_row_weights(
        xi_rows.len(),
        &off_indices,
        y_rows,
        &active_rows,
        row_weights,
    )?;
    let n_off = off_indices.len().max(1) as f64;
    let mut row_mean_w = [0.0_f64; GRA_OUT_DELTA_DIM];
    for &r in &active_rows {
        row_mean_w[r] = off_indices.iter().map(|&s| w_rows[s][r]).sum::<f64>() / n_off;
    }
    let dataset = GraTierDataset {
        xi_dim,
        xi_rows,
        y_rows,
        w_rows: &w_rows,
        active_rows: &active_rows,
        off_indices: &off_indices,
    };

    init_input_and_swiglu_subspace(&mut params, &dataset);
    seed_whitened_entmax_prototypes(&mut params, &dataset);
    seed_subspace_pade_num(&mut params, &dataset);
    calibrate_trust_radius_for_samples(&mut params, xi_dim, xi_rows, cfg.trust_radius_mh as f64);
    solve_linear_head_bibo_fista(&mut params, &dataset, stage_bounds, cfg.ridge_lambda);

    let use_sparse_masks = matches!(profile, GraTierProfile::Ultra);
    let (d_prof, h_prof, m_prof, _) = params.profile.dims();
    let mut cooccur_xi = [[false; GRA_MAX_XI]; GRA_MAX_XI];
    for &s_idx in &off_indices {
        let row = &xi_rows[s_idx];
        for i in 0..xi_dim {
            if row[i].abs() > 1.0e-9 {
                for j in 0..xi_dim {
                    if row[j].abs() > 1.0e-9 {
                        cooccur_xi[i][j] = true;
                    }
                }
            }
        }
    }
    let mut row_xi_masks = [0_u32; super::super::model::GRA_MAX_D];
    for r in 0..d_prof {
        for c in 0..xi_dim.min(32) {
            if params.w_in[r][c].abs() > 1.0e-12 {
                row_xi_masks[r] |= 1_u32 << c;
            }
        }
    }
    let mut h_xi_masks = [0_u32; super::super::model::GRA_MAX_H];
    for r in 0..h_prof {
        for c in 0..d_prof {
            if params.w_g[r][c].abs() > 1.0e-12 || params.w_v[r][c].abs() > 1.0e-12 {
                h_xi_masks[r] |= row_xi_masks[c];
            }
        }
    }
    for r in 0..d_prof {
        if row_xi_masks[r] == 0 {
            for c in 0..h_prof {
                if params.w_o[r][c].abs() > 1.0e-12 {
                    row_xi_masks[r] |= h_xi_masks[c];
                }
            }
        }
    }
    let masks_cooccur = |m_a: u32, m_b: u32| -> bool {
        if m_a == 0 || m_b == 0 {
            return true;
        }
        for i in 0..xi_dim.min(32) {
            if (m_a & (1_u32 << i)) != 0 {
                for j in 0..xi_dim.min(32) {
                    if (m_b & (1_u32 << j)) != 0 && !cooccur_xi[i][j] {
                        return false;
                    }
                }
            }
        }
        true
    };
    let w_in_mask: [[bool; GRA_MAX_XI]; super::super::model::GRA_MAX_D] =
        core::array::from_fn(|r| {
            core::array::from_fn(|c| {
                r < d_prof && c < xi_dim && masks_cooccur(row_xi_masks[r], 1_u32 << c)
            })
        });
    let w_g_mask: [[bool; super::super::model::GRA_MAX_D]; super::super::model::GRA_MAX_H] =
        core::array::from_fn(|r| {
            core::array::from_fn(|c| {
                r < h_prof && c < d_prof && masks_cooccur(h_xi_masks[r], row_xi_masks[c])
            })
        });
    let w_v_mask = w_g_mask;
    let w_o_mask: [[bool; super::super::model::GRA_MAX_H]; super::super::model::GRA_MAX_D] =
        core::array::from_fn(|r| {
            core::array::from_fn(|c| {
                r < d_prof && c < h_prof && masks_cooccur(row_xi_masks[r], h_xi_masks[c])
            })
        });
    let w_num_block_owner: [Option<usize>; GRA_MAX_M] = core::array::from_fn(|k| {
        if k == 0 || k >= m_prof {
            None
        } else {
            let mut blk_opt = None;
            for (c, &v) in params.w_num[k][..d_prof].iter().enumerate() {
                if v.abs() > 1.0e-12 {
                    let b = c / 4;
                    match blk_opt {
                        None => blk_opt = Some(b),
                        Some(prev) if prev != b => return None,
                        _ => {}
                    }
                }
            }
            blk_opt
        }
    });

    let mut best_params = params.clone();
    let mut best_mse = eval_active_weighted_mse(&params, &dataset);
    let mut best_score =
        best_mse + 1.0e-4 * eval_v_proto_weighted_mean_sq(&params, &active_rows, &row_mean_w);

    let mut adam = AdamCoreState::default();
    let scale_inv = 1.0 / (off_indices.len() as f64);

    if best_mse > 1.0e-7 {
        for epoch in 0..cfg.max_epochs {
            let mut grad_acc = GraParamGrads::default();
            for &s_idx in &off_indices {
                let (out, cache) =
                    eval_gra_forward(&params, &xi_rows[s_idx][..xi_dim], [0.0; 4], [0.0; 4], 0.0);
                let d_out = build_output_error_grad(
                    &out,
                    &y_rows[s_idx],
                    &w_rows[s_idx],
                    &active_rows,
                    scale_inv,
                );
                let g = pullback_gra(&params, &cache, &d_out);
                accumulate_core_grads(&mut grad_acc, &g, &params);
            }
            add_bibo_hull_penalty_grads(&params, stage_bounds, &active_rows, &mut grad_acc);
            let (d, h, m_cnt, r_pade) = params.profile.dims();
            // Keep `w_den` anchored cleanly, keep `w_num` block-local, gently regularize `v_proto`,
            // and damp `w_in`/`w_o` drift so disjoint sweeps superpose linearly at unseen corners.
            for r in 0..r_pade {
                for c in 0..d {
                    grad_acc.d_w_den[r][c] += 0.5 * params.w_den[r][c];
                }
            }
            grad_acc.d_w_num[0] = [0.0; super::super::model::GRA_MAX_D];
            for k in 1..m_cnt {
                if let Some(blk) = w_num_block_owner[k] {
                    for (c, g) in grad_acc.d_w_num[k][..d].iter_mut().enumerate() {
                        if c / 4 != blk {
                            *g = 0.0;
                        }
                    }
                }
                for &r in &active_rows {
                    grad_acc.d_v_proto[k][r] += 1.0e-3 * row_mean_w[r] * params.v_proto[k][r];
                }
            }
            for r in 0..d {
                for c in 0..params.xi_dim.min(GRA_MAX_XI) {
                    if use_sparse_masks && !w_in_mask[r][c] {
                        grad_acc.d_w_in[r][c] = 0.0;
                    } else {
                        grad_acc.d_w_in[r][c] *= 0.05;
                    }
                }
                for c in 0..h {
                    if use_sparse_masks && !w_o_mask[r][c] {
                        grad_acc.d_w_o[r][c] = 0.0;
                    } else {
                        grad_acc.d_w_o[r][c] *= 0.2;
                    }
                }
            }
            if use_sparse_masks {
                for r in 0..h {
                    for c in 0..d {
                        if !w_g_mask[r][c] {
                            grad_acc.d_w_g[r][c] = 0.0;
                        }
                        if !w_v_mask[r][c] {
                            grad_acc.d_w_v[r][c] = 0.0;
                        }
                    }
                }
            }
            adam.step(&mut params, &grad_acc, cfg.lr, epoch + 1);
            sanitize_gra_params(&mut params);

            if (epoch + 1) % 10 == 0 || epoch + 1 == cfg.max_epochs {
                solve_linear_head_bibo_fista(&mut params, &dataset, stage_bounds, cfg.ridge_lambda);
                let cur_mse = eval_active_weighted_mse(&params, &dataset);
                let cur_score = cur_mse
                    + 1.0e-4 * eval_v_proto_weighted_mean_sq(&params, &active_rows, &row_mean_w);
                if cur_mse.is_finite() && cur_score <= best_score {
                    best_mse = cur_mse;
                    best_score = cur_score;
                    best_params = params.clone();
                }
            }
        }
    }

    let _ = best_mse;
    quantize_params_f32_mirror(&mut best_params);
    solve_linear_head_bibo_fista(&mut best_params, &dataset, stage_bounds, cfg.ridge_lambda);
    enforce_bibo_hull_projection(&mut best_params, stage_bounds)?;
    quantize_params_f32_mirror(&mut best_params);
    let final_bibo = enforce_bibo_hull_projection(&mut best_params, stage_bounds)?;
    let final_mse = eval_active_weighted_mse(&best_params, &dataset);

    Ok((best_params, final_bibo, final_mse))
}

fn build_output_error_grad(
    out: &GraOutputs,
    target: &[f64; GRA_OUT_DELTA_DIM],
    sample_weights: &[f64; GRA_OUT_DELTA_DIM],
    active_rows: &[usize],
    scale: f64,
) -> GraOutputsGrad {
    let mut d = GraOutputsGrad::default();
    for &r in active_rows {
        let w = sample_weights[r];
        if w <= 0.0 {
            continue;
        }
        let err = match r {
            0..=31 => out.stage_targets[r] - target[r],
            33..=40 => out.z_stage[r - 33] - target[r],
            45..=50 => out.g_edge[r - 45] - target[r],
            51..=66 => out.op_t_q[r - 51] - target[r],
            _ => 0.0,
        } * (w * scale);
        match r {
            0..=31 => d.d_stage_targets[r] = err,
            33..=40 => d.d_z_stage[r - 33] = err,
            45..=50 => d.d_g_edge[r - 45] = err,
            51..=66 => d.d_op_t_q[r - 51] = err,
            _ => {}
        }
    }
    d
}

fn eval_active_weighted_mse(params: &GraParams, dataset: &GraTierDataset<'_>) -> f64 {
    if dataset.off_indices.is_empty() || dataset.active_rows.is_empty() {
        return 0.0;
    }
    let mut wsse = 0.0_f64;
    let mut wsum = 0.0_f64;
    for &s in dataset.off_indices {
        let (out, _) = eval_gra_forward(
            params,
            &dataset.xi_rows[s][..dataset.xi_dim],
            [0.0; 4],
            [0.0; 4],
            0.0,
        );
        for &r in dataset.active_rows {
            let w = dataset.w_rows[s][r];
            if w <= 0.0 {
                continue;
            }
            let pred = match r {
                0..=31 => out.stage_targets[r],
                33..=40 => out.z_stage[r - 33],
                45..=50 => out.g_edge[r - 45],
                51..=66 => out.op_t_q[r - 51],
                _ => 0.0,
            };
            let diff = pred - dataset.y_rows[s][r];
            wsse += w * diff * diff;
            wsum += w;
        }
    }
    if wsum <= 1.0e-18 { 0.0 } else { wsse / wsum }
}

fn add_slice(dst: &mut [f64], src: &[f64]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += s;
    }
}

fn accumulate_core_grads(acc: &mut GraParamGrads, g: &GraParamGrads, params: &GraParams) {
    let (d, h, m, r_pade) = params.profile.dims();
    let xi_dim = params.xi_dim.min(GRA_MAX_XI);
    for r in 0..d {
        add_slice(&mut acc.d_w_in[r][..xi_dim], &g.d_w_in[r][..xi_dim]);
        add_slice(&mut acc.d_w_o[r][..h], &g.d_w_o[r][..h]);
    }
    for r in 0..h {
        add_slice(&mut acc.d_w_g[r][..d], &g.d_w_g[r][..d]);
        add_slice(&mut acc.d_w_v[r][..d], &g.d_w_v[r][..d]);
    }
    for r in 0..r_pade {
        add_slice(&mut acc.d_w_den[r][..d], &g.d_w_den[r][..d]);
    }
    for k in 0..m {
        add_slice(&mut acc.d_w_num[k][..d], &g.d_w_num[k][..d]);
        if k > 0 {
            add_slice(&mut acc.d_v_proto[k], &g.d_v_proto[k]);
        }
    }
    for r in 0..GRA_OUT_DELTA_DIM {
        add_slice(&mut acc.d_w_rat_direct[r][..m], &g.d_w_rat_direct[r][..m]);
    }
}

#[derive(Default)]
struct AdamCoreState {
    m: GraParamGrads,
    v: GraParamGrads,
}

impl AdamCoreState {
    fn update_slice(
        w: &mut [f64],
        m: &mut [f64],
        v: &mut [f64],
        g: &[f64],
        step_scale: f64,
        inv_b2: f64,
        limit: f64,
    ) {
        const BETA1: f64 = 0.9;
        const BETA2: f64 = 0.999;
        const EPS: f64 = 1.0e-8;
        for i in 0..w.len() {
            let gr = if g[i].is_finite() {
                g[i].clamp(-10.0, 10.0)
            } else {
                0.0
            };
            m[i] = BETA1 * m[i] + (1.0 - BETA1) * gr;
            v[i] = BETA2 * v[i] + (1.0 - BETA2) * gr * gr;
            let denom = (v[i] * inv_b2).sqrt() + EPS;
            let next = w[i] - step_scale * (m[i] / denom);
            w[i] = if next.is_finite() {
                next.clamp(-limit, limit)
            } else {
                0.0
            };
        }
    }

    fn step(&mut self, params: &mut GraParams, grads: &GraParamGrads, lr: f64, t: usize) {
        let step_scale = lr / (1.0 - 0.9_f64.powi(t as i32));
        let inv_b2 = 1.0 / (1.0 - 0.999_f64.powi(t as i32));
        let (d, h, m_cnt, r_pade) = params.profile.dims();
        let xi_dim = params.xi_dim.min(GRA_MAX_XI);
        for r in 0..d {
            Self::update_slice(
                &mut params.w_in[r][..xi_dim],
                &mut self.m.d_w_in[r][..xi_dim],
                &mut self.v.d_w_in[r][..xi_dim],
                &grads.d_w_in[r][..xi_dim],
                step_scale,
                inv_b2,
                8.0,
            );
            Self::update_slice(
                &mut params.w_o[r][..h],
                &mut self.m.d_w_o[r][..h],
                &mut self.v.d_w_o[r][..h],
                &grads.d_w_o[r][..h],
                step_scale,
                inv_b2,
                4.0,
            );
        }
        for r in 0..h {
            Self::update_slice(
                &mut params.w_g[r][..d],
                &mut self.m.d_w_g[r][..d],
                &mut self.v.d_w_g[r][..d],
                &grads.d_w_g[r][..d],
                step_scale,
                inv_b2,
                6.0,
            );
            Self::update_slice(
                &mut params.w_v[r][..d],
                &mut self.m.d_w_v[r][..d],
                &mut self.v.d_w_v[r][..d],
                &grads.d_w_v[r][..d],
                step_scale,
                inv_b2,
                6.0,
            );
        }
        for r in 0..r_pade {
            Self::update_slice(
                &mut params.w_den[r][..d],
                &mut self.m.d_w_den[r][..d],
                &mut self.v.d_w_den[r][..d],
                &grads.d_w_den[r][..d],
                step_scale,
                inv_b2,
                PADE_DEN_MAX.min(2.0),
            );
            for w in &mut params.w_den[r][..d] {
                *w = w.clamp(PADE_DEN_MIN, PADE_DEN_MAX);
            }
        }
        for k in 0..m_cnt {
            Self::update_slice(
                &mut params.w_num[k][..d],
                &mut self.m.d_w_num[k][..d],
                &mut self.v.d_w_num[k][..d],
                &grads.d_w_num[k][..d],
                step_scale,
                inv_b2,
                8.0,
            );
            if k > 0 {
                Self::update_slice(
                    &mut params.v_proto[k],
                    &mut self.m.d_v_proto[k],
                    &mut self.v.d_v_proto[k],
                    &grads.d_v_proto[k],
                    step_scale,
                    inv_b2,
                    32.0,
                );
            }
        }
        for r in 0..GRA_OUT_DELTA_DIM {
            if r == 31 || r == 32 || (41..45).contains(&r) {
                continue;
            }
            Self::update_slice(
                &mut params.w_rat_direct[r][..m_cnt],
                &mut self.m.d_w_rat_direct[r][..m_cnt],
                &mut self.v.d_w_rat_direct[r][..m_cnt],
                &grads.d_w_rat_direct[r][..m_cnt],
                step_scale,
                inv_b2,
                32.0,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::control::clamp::{
        ControlKindSpec, ControlSpec, StageStabilityConstraint, audit_phase1_controls,
    };
    use crate::control::gra::fit::{
        GraControlSample, GraFitConfig, RowSensitivityWeights, fit_and_pack_gra_audited,
        fit_and_pack_gra_audited_with_weights,
    };
    use crate::control::gra::forward::eval_gra_forward;
    use crate::control::gra::model::GraUnrotatedBasis;
    use dnam_vm::control::{ControlClampDescriptor, STAGE_TARGET_SLOTS};

    #[test]
    fn test_gra_disjoint_switch_superposition_and_bibo_safe_at_unseen_combination() {
        let specs = vec![
            ControlSpec {
                kind: ControlKindSpec::Range {
                    declared_min: -1.0,
                    declared_max: 1.0,
                    default_val: 0.0,
                    obs_min: -1.0,
                    obs_max: 1.0,
                    unique_values: 3,
                    lobatto_anchors: [-1.0, 0.0, 1.0],
                },
            },
            ControlSpec {
                kind: ControlKindSpec::Switch {
                    num_options: 3,
                    default_opt: 0,
                    declared_mask: 0b111,
                    observed_mask: 0b111,
                },
            },
            ControlSpec {
                kind: ControlKindSpec::Switch {
                    num_options: 3,
                    default_opt: 1,
                    declared_mask: 0b111,
                    observed_mask: 0b111,
                },
            },
        ];
        let phase1 = audit_phase1_controls(&specs, &StageStabilityConstraint::default()).unwrap();
        let make_sample =
            |c0: f32, sw0: u8, sw1: u8, s0: f64, s2: f64, s10: f64, s11: f64, s22: f64| {
                let mut st = [0.0_f64; STAGE_TARGET_SLOTS];
                st[0] = s0;
                st[2] = s2;
                st[10] = s10;
                st[11] = s11;
                st[22] = s22;
                let mut s = GraControlSample::from_cp1(&crate::control::cp1::Cp1ControlSample {
                    phys_controls: vec![c0, f32::from(sw0), f32::from(sw1)],
                    switch_options: vec![0, sw0, sw1],
                    stage_targets_base: st,
                    stage_targets_ultra_delta: None,
                });
                s.stage_targets_base = st;
                s
            };
        let samples = vec![
            make_sample(0.0, 0, 1, 0.0, 0.0, 0.0, 0.0, 0.0),
            make_sample(-1.0, 0, 1, 0.0, 0.0, 0.0, 0.0, -0.20),
            make_sample(-0.5, 0, 1, 0.0, 0.0, 0.0, 0.0, -0.10),
            make_sample(0.5, 0, 1, 0.0, 0.0, 0.0, 0.0, 0.10),
            make_sample(1.0, 0, 1, 0.0, 0.0, 0.0, 0.0, 0.20),
            make_sample(0.0, 1, 1, -0.15, 0.10, 0.0, 0.0, 0.0),
            make_sample(0.0, 2, 1, -0.35, 0.25, 0.0, 0.0, 0.0),
            make_sample(0.0, 0, 0, 0.0, 0.0, 0.30, -0.22, 0.0),
            make_sample(0.0, 0, 2, 0.0, 0.0, -0.18, 0.15, 0.0),
        ];

        let bundle =
            fit_and_pack_gra_audited(&specs, &phase1, &samples, &[], GraFitConfig::default())
                .unwrap();
        assert!(bundle.bibo_base.is_bibo_safe);
        assert!(bundle.fit_mse_base < 1.0e-5, "mse={}", bundle.fit_mse_base);
        let ultra = bundle.gra_ultra.as_ref().expect("Ultra GRA fitted");
        assert!(
            bundle.bibo_ultra.as_ref().is_some_and(|b| b.is_bibo_safe),
            "Ultra BIBO unsafe"
        );
        assert!(
            bundle.fit_mse_ultra < 5.0e-5,
            "ultra_mse={}",
            bundle.fit_mse_ultra
        );

        // Unseen combination `[(1, 2.0), (2, 0.0)]` (`sw0=2, sw1=0`) must superpose linearly.
        let descs: Vec<ControlClampDescriptor> = phase1
            .wire_descriptors
            .iter()
            .map(ControlClampDescriptor::from_wire)
            .collect();
        let basis = GraUnrotatedBasis::from_descriptors(&descs, &[0.0, 0.0, 0.0], &[0, 2, 0]);
        let (out, _) = eval_gra_forward(ultra, &basis.xi[..basis.len], [0.0; 4], [0.0; 4], 0.0);
        assert!(
            (out.stage_targets[0] - (-0.35)).abs() < 0.03,
            "s0={}",
            out.stage_targets[0]
        );
        assert!(
            (out.stage_targets[2] - 0.25).abs() < 0.03,
            "s2={}",
            out.stage_targets[2]
        );
        assert!(
            (out.stage_targets[10] - 0.30).abs() < 0.03,
            "s10={}",
            out.stage_targets[10]
        );
        assert!(
            (out.stage_targets[11] - (-0.22)).abs() < 0.03,
            "s11={}",
            out.stage_targets[11]
        );
        assert!(
            (out.stage_targets[22] - 0.0).abs() < 0.02,
            "s22={}",
            out.stage_targets[22]
        );
    }

    #[test]
    fn test_gra_weighted_fit_recovers_small_sensitive_slots_and_zeros_nullspace() {
        let specs = vec![ControlSpec {
            kind: ControlKindSpec::Range {
                declared_min: -1.0,
                declared_max: 1.0,
                default_val: 0.0,
                obs_min: -1.0,
                obs_max: 1.0,
                unique_values: 5,
                lobatto_anchors: [-1.0, 0.0, 1.0],
            },
        }];
        let phase1 = audit_phase1_controls(&specs, &StageStabilityConstraint::default()).unwrap();
        let make_pt = |c0: f32| {
            let x = f64::from(c0);
            let mut st = [0.0_f64; STAGE_TARGET_SLOTS];
            st[1] = 0.02 * x; // small-scale sensitive slot (svf_g_oct)
            st[5] = 0.50 * x; // nullspace slot (explicitly zeroed weight)
            st[18] = 32.0 * x; // large-scale slot (ramp_rate_hz)
            let mut g_edge = [0.0_f64; 6];
            g_edge[0] = 0.015 * x;
            let mut op_t_q = [0.0_f64; 16];
            op_t_q[0] = 0.03 * x;
            GraControlSample {
                phys_controls: vec![c0],
                switch_options: vec![0],
                stage_targets_base: st,
                stage_targets_ultra_delta: None,
                z_stage_base: [0.0; 8],
                z_stage_ultra_delta: None,
                g_edge_base: g_edge,
                g_edge_ultra_delta: None,
                op_t_q_base: op_t_q,
                op_t_q_ultra_delta: None,
            }
        };
        let samples = vec![
            make_pt(0.0),
            make_pt(-1.0),
            make_pt(-0.5),
            make_pt(0.5),
            make_pt(1.0),
        ];
        let mut stage_sens = vec![[0.0_f64; STAGE_TARGET_SLOTS]; samples.len()];
        for (i, row) in stage_sens.iter_mut().enumerate() {
            if i > 0 {
                row[1] = 2500.0;
                row[5] = 0.0; // nullspace
                row[18] = 1.0e-3;
            }
        }
        let rw = RowSensitivityWeights::from_stage_slot_sensitivities(stage_sens);
        let bundle = fit_and_pack_gra_audited_with_weights(
            &specs,
            &phase1,
            &samples,
            &[],
            GraFitConfig::default(),
            Some(&rw),
        )
        .unwrap();
        assert!(bundle.bibo_base.is_bibo_safe);

        let descs: Vec<ControlClampDescriptor> = phase1
            .wire_descriptors
            .iter()
            .map(ControlClampDescriptor::from_wire)
            .collect();
        let basis_star = GraUnrotatedBasis::from_descriptors(&descs, &[0.0], &[0]);
        let (out_star, _) = eval_gra_forward(
            &bundle.gra_base,
            &basis_star.xi[..basis_star.len],
            [0.0; 4],
            [0.0; 4],
            0.0,
        );
        assert!(out_star.to_flat().iter().all(|&v| v == 0.0));

        let basis_off = GraUnrotatedBasis::from_descriptors(&descs, &[1.0], &[0]);
        let (out_off, _) = eval_gra_forward(
            &bundle.gra_base,
            &basis_off.xi[..basis_off.len],
            [0.0; 4],
            [0.0; 4],
            0.0,
        );
        assert!(
            (out_off.stage_targets[1] - 0.02).abs() < 4.0e-4,
            "small slot 1={}",
            out_off.stage_targets[1]
        );
        assert_eq!(out_off.stage_targets[5], 0.0);
        assert!(
            (out_off.g_edge[0] - 0.015).abs() < 4.0e-4,
            "g_edge[0]={}",
            out_off.g_edge[0]
        );
        assert!(
            (out_off.op_t_q[0] - 0.03).abs() < 6.0e-4,
            "op_t_q[0]={}",
            out_off.op_t_q[0]
        );
        assert!(
            (out_off.stage_targets[18] - 32.0).abs() < 0.8,
            "large slot 18={}",
            out_off.stage_targets[18]
        );
    }
}
