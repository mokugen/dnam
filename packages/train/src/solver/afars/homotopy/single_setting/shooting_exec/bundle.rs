//! Multi-shot `8-Domain UATT` composite forward, adjoint, and 4-group pullback evaluation bundle
//! across the `4` warm-carried shooting windows (`ADR-0030`, `REQ-4.3`).

use dnam_vm::bin::{AFARS_Z_HEAD_DIM, AfarsTargetKind};

use crate::error::TrainError;
use crate::perceptual::loss::{
    N_DUAL_DOMAINS, UattDomainRawLoss, UattLossBreakdown, UattLossConfig, UattLossEvaluator,
    UattLossWeights, build_dry_guide_signal,
};
use crate::solver::eval::{
    SonaV5CarryState, eval_v5_model_chunked_bptt_carrying_state,
    eval_v5_model_forward_carrying_state,
};
use crate::solver::model::SonaV5ModelF64;

use super::super::super::super::ctrl_latch::{AppliedAfarsModelF64, pullback_afars_targets_f64};
use super::super::super::AfarsHomotopyConfig;
use super::super::super::subspace_lm::{
    SUBSPACE_LM_GROUP_COUNT, group_weights_active, split_uatt_four_domain_groups,
};
use super::super::pullback::FourGroupPullback;
use super::super::shooting::{
    MULTIPLE_SHOOTING_NUM_SHOTS, MULTIPLE_SHOOTING_TOTAL_FRAMES, MultipleShootingPlan,
    ShootingWindow,
};

pub(super) struct CompositeForwardEval {
    pub(super) total: f64,
    pub(super) r_groups: [f64; SUBSPACE_LM_GROUP_COUNT],
    pub(super) raw: UattDomainRawLoss,
    pub(super) shot_out_l: [Vec<f64>; MULTIPLE_SHOOTING_NUM_SHOTS],
    pub(super) shot_out_r: [Vec<f64>; MULTIPLE_SHOOTING_NUM_SHOTS],
    pub(super) last_carry: SonaV5CarryState,
}

pub(super) struct MultiShotEvaluators {
    pub(super) shots: [ShootingWindow; MULTIPLE_SHOOTING_NUM_SHOTS],
    pub(super) weights: [f64; MULTIPLE_SHOOTING_NUM_SHOTS],
    pub(super) evals: [UattLossEvaluator; MULTIPLE_SHOOTING_NUM_SHOTS],
    pub(super) union_mask: [bool; N_DUAL_DOMAINS],
    domain_weight_sum: [f64; N_DUAL_DOMAINS],
}

impl MultiShotEvaluators {
    pub(super) fn build(
        plan: &MultipleShootingPlan,
        dry_l: &[f64],
        dry_r: &[f64],
        tgt_l: &[f64],
        tgt_r: &[f64],
        cfg: &AfarsHomotopyConfig,
        cfg_weights: UattLossWeights,
    ) -> Result<Self, TrainError> {
        let mut evals_vec = Vec::with_capacity(MULTIPLE_SHOOTING_NUM_SHOTS);
        let mut weights = [0.0_f64; MULTIPLE_SHOOTING_NUM_SHOTS];
        let mut union_mask = [false; N_DUAL_DOMAINS];
        let mut domain_weight_sum = [0.0_f64; N_DUAL_DOMAINS];

        for (k, shot) in plan.shots.iter().enumerate() {
            let dl = &dry_l[shot.start..shot.end()];
            let dr = &dry_r[shot.start..shot.end()];
            let tl = &tgt_l[shot.start..shot.end()];
            let tr = &tgt_r[shot.start..shot.end()];
            let warmup = if shot.start >= 256 {
                0
            } else {
                cfg.warmup_frames.min(shot.len.saturating_sub(64))
            };
            let guide = build_dry_guide_signal(dl, dr, !cfg.is_stereo);
            let ev = UattLossEvaluator::new(
                &guide,
                tl,
                tr,
                UattLossConfig {
                    sample_rate_hz: cfg.sample_rate_hz,
                    warmup,
                    is_stereo: cfg.is_stereo,
                    weights: cfg_weights,
                    ..UattLossConfig::default()
                },
            )?;
            let w_k = (shot.len as f64) / (MULTIPLE_SHOOTING_TOTAL_FRAMES as f64);
            weights[k] = w_k;
            let mask_k = ev.active_domain_mask();
            for d in 0..N_DUAL_DOMAINS {
                if mask_k[d] {
                    union_mask[d] = true;
                    domain_weight_sum[d] += w_k;
                }
            }
            evals_vec.push(ev);
        }
        let mut iter = evals_vec.into_iter();
        let evals = core::array::from_fn(|_| {
            iter.next()
                .expect("exactly MULTIPLE_SHOOTING_NUM_SHOTS evaluators built")
        });
        Ok(Self {
            shots: plan.shots,
            weights,
            evals,
            union_mask,
            domain_weight_sum,
        })
    }

    pub(super) fn eval_forward(
        &mut self,
        applied: &AppliedAfarsModelF64,
        dry_l: &[f64],
        dry_r: &[f64],
        carries: &[SonaV5CarryState; MULTIPLE_SHOOTING_NUM_SHOTS],
        uatt_weights: &UattLossWeights,
    ) -> Result<CompositeForwardEval, TrainError> {
        let mut total = 0.0_f64;
        let mut group_loss = [0.0_f64; SUBSPACE_LM_GROUP_COUNT];
        let mut raw_acc = [0.0_f64; N_DUAL_DOMAINS];
        let mut out_l_vec = Vec::with_capacity(MULTIPLE_SHOOTING_NUM_SHOTS);
        let mut out_r_vec = Vec::with_capacity(MULTIPLE_SHOOTING_NUM_SHOTS);
        let mut last_carry = SonaV5CarryState::default();

        for k in 0..MULTIPLE_SHOOTING_NUM_SHOTS {
            let shot = self.shots[k];
            let w_k = self.weights[k];
            let (fwd_k, next_c) = eval_v5_model_forward_carrying_state(
                &applied.model,
                &dry_l[shot.start..shot.end()],
                &dry_r[shot.start..shot.end()],
                &applied.eval_cfg,
                Some(&carries[k]),
            )?;
            let bd_k = self.evals[k].eval_and_adjoint(
                &fwd_k.out_l,
                &fwd_k.out_r,
                uatt_weights,
                None,
                None,
            )?;
            total += w_k * bd_k.total;
            accumulate_group_losses(&bd_k, w_k, &mut group_loss);
            let raw_arr = bd_k.raw.as_dual_array();
            for d in 0..N_DUAL_DOMAINS {
                raw_acc[d] += w_k * raw_arr[d];
            }
            out_l_vec.push(fwd_k.out_l);
            out_r_vec.push(fwd_k.out_r);
            last_carry = next_c;
        }

        for d in 0..N_DUAL_DOMAINS {
            if self.domain_weight_sum[d] > 1.0e-12 {
                raw_acc[d] /= self.domain_weight_sum[d];
            }
        }
        let r_groups = core::array::from_fn(|g| (2.0 * group_loss[g].max(0.0)).sqrt());
        let mut it_l = out_l_vec.into_iter();
        let mut it_r = out_r_vec.into_iter();
        Ok(CompositeForwardEval {
            total,
            r_groups,
            raw: UattDomainRawLoss::from_dual_array(&raw_acc),
            shot_out_l: core::array::from_fn(|_| it_l.next().unwrap_or_default()),
            shot_out_r: core::array::from_fn(|_| it_r.next().unwrap_or_default()),
            last_carry,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_grad(
        &mut self,
        board_model: &SonaV5ModelF64,
        applied: &AppliedAfarsModelF64,
        dry_l: &[f64],
        dry_r: &[f64],
        shot_out_l: &[Vec<f64>; MULTIPLE_SHOOTING_NUM_SHOTS],
        shot_out_r: &[Vec<f64>; MULTIPLE_SHOOTING_NUM_SHOTS],
        carries: &[SonaV5CarryState; MULTIPLE_SHOOTING_NUM_SHOTS],
        uatt_weights: &UattLossWeights,
        target_kinds: &[AfarsTargetKind],
        theta: &[f64],
    ) -> Result<(Vec<f64>, [f64; AFARS_Z_HEAD_DIM]), TrainError> {
        let n_coords = target_kinds.len();
        let mut g_theta = vec![0.0_f64; n_coords];
        let mut g_z = [0.0_f64; AFARS_Z_HEAD_DIM];

        for k in 0..MULTIPLE_SHOOTING_NUM_SHOTS {
            let shot = self.shots[k];
            let w_k = self.weights[k];
            let mut adj_l = vec![0.0_f64; shot.len];
            let mut adj_r = vec![0.0_f64; shot.len];
            let _ = self.evals[k].eval_and_adjoint(
                &shot_out_l[k],
                &shot_out_r[k],
                uatt_weights,
                Some(&mut adj_l),
                Some(&mut adj_r),
            )?;
            let (bptt, _) = eval_v5_model_chunked_bptt_carrying_state(
                &applied.model,
                &dry_l[shot.start..shot.end()],
                &dry_r[shot.start..shot.end()],
                &adj_l,
                &adj_r,
                &applied.eval_cfg,
                Some(&carries[k]),
            )?;
            let (gt_k, gz_k) =
                pullback_afars_targets_f64(board_model, applied, &bptt.grads, target_kinds, theta);
            for i in 0..n_coords {
                if gt_k[i].is_finite() {
                    g_theta[i] += w_k * gt_k[i];
                }
            }
            for m in 0..AFARS_Z_HEAD_DIM {
                if gz_k[m].is_finite() {
                    g_z[m] += w_k * gz_k[m];
                }
            }
        }
        Ok((g_theta, g_z))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_four_group_pullback(
        &mut self,
        board_model: &SonaV5ModelF64,
        applied: &AppliedAfarsModelF64,
        dry_l: &[f64],
        dry_r: &[f64],
        shot_out_l: &[Vec<f64>; MULTIPLE_SHOOTING_NUM_SHOTS],
        shot_out_r: &[Vec<f64>; MULTIPLE_SHOOTING_NUM_SHOTS],
        carries: &[SonaV5CarryState; MULTIPLE_SHOOTING_NUM_SHOTS],
        base_weights: &UattLossWeights,
        target_kinds: &[AfarsTargetKind],
        theta: &[f64],
    ) -> FourGroupPullback {
        let n_coords = target_kinds.len();
        let groups = split_uatt_four_domain_groups(base_weights);
        let mut b_theta = core::array::from_fn(|_| vec![0.0_f64; n_coords]);
        let mut b_z = [[0.0_f64; AFARS_Z_HEAD_DIM]; SUBSPACE_LM_GROUP_COUNT];
        let mut total_g_theta = vec![0.0_f64; n_coords];
        let mut total_g_z = [0.0_f64; AFARS_Z_HEAD_DIM];

        for (g_idx, grp_w) in groups.iter().enumerate() {
            if !group_weights_active(grp_w) {
                continue;
            }
            let mut grp_loss = 0.0_f64;
            let mut grp_g_th = vec![0.0_f64; n_coords];
            let mut grp_g_z = [0.0_f64; AFARS_Z_HEAD_DIM];

            for k in 0..MULTIPLE_SHOOTING_NUM_SHOTS {
                let shot = self.shots[k];
                let w_k = self.weights[k];
                let mut adj_l = vec![0.0_f64; shot.len];
                let mut adj_r = vec![0.0_f64; shot.len];
                let Ok(bd) = self.evals[k].eval_and_adjoint(
                    &shot_out_l[k],
                    &shot_out_r[k],
                    grp_w,
                    Some(&mut adj_l),
                    Some(&mut adj_r),
                ) else {
                    continue;
                };
                if !bd.total.is_finite() || bd.total <= 0.0 {
                    continue;
                }
                grp_loss += w_k * bd.total;
                let Ok((bptt, _)) = eval_v5_model_chunked_bptt_carrying_state(
                    &applied.model,
                    &dry_l[shot.start..shot.end()],
                    &dry_r[shot.start..shot.end()],
                    &adj_l,
                    &adj_r,
                    &applied.eval_cfg,
                    Some(&carries[k]),
                ) else {
                    continue;
                };
                let (gt_k, gz_k) = pullback_afars_targets_f64(
                    board_model,
                    applied,
                    &bptt.grads,
                    target_kinds,
                    theta,
                );
                for i in 0..n_coords {
                    if gt_k[i].is_finite() {
                        grp_g_th[i] += w_k * gt_k[i];
                    }
                }
                for m in 0..AFARS_Z_HEAD_DIM {
                    if gz_k[m].is_finite() {
                        grp_g_z[m] += w_k * gz_k[m];
                    }
                }
            }

            for i in 0..n_coords {
                total_g_theta[i] += grp_g_th[i];
            }
            for m in 0..AFARS_Z_HEAD_DIM {
                total_g_z[m] += grp_g_z[m];
            }
            if grp_loss > 1.0e-12 {
                let inv_r = 1.0 / (2.0 * grp_loss).sqrt().max(1.0e-6);
                for i in 0..n_coords {
                    let v = grp_g_th[i] * inv_r;
                    b_theta[g_idx][i] = if v.is_finite() {
                        v.clamp(-1.0e4, 1.0e4)
                    } else {
                        0.0
                    };
                }
                for m in 0..AFARS_Z_HEAD_DIM {
                    let v = grp_g_z[m] * inv_r;
                    b_z[g_idx][m] = if v.is_finite() {
                        v.clamp(-1.0e4, 1.0e4)
                    } else {
                        0.0
                    };
                }
            }
        }

        FourGroupPullback {
            b_theta,
            b_z,
            total_g_theta,
            total_g_z,
        }
    }
}

fn accumulate_group_losses(
    bd: &UattLossBreakdown,
    w: f64,
    group_loss: &mut [f64; SUBSPACE_LM_GROUP_COUNT],
) {
    group_loss[0] += w * (bd.phase_lock + bd.ltas_erb + bd.rba + bd.oob).max(0.0);
    group_loss[1] += w * (bd.harm_fine + bd.skew_5view).max(0.0);
    group_loss[2] += w * (bd.dyn_env + bd.env_ot).max(0.0);
    group_loss[3] += w * (bd.mod_am + bd.bispectrum + bd.fm_spin + bd.stereo).max(0.0);
}
