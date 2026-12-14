//! Tier-scoped joint parameter/gradient codec (`[Strip_t, {T_t, P, Q}, W_ro,t, z_stage/W_ro_head,
//! GraRowPartitionMask]`), Picard-adjusted `< 1 ms` `[30, 58, 114, 226]` Block-Triangular `VarPro`
//! `StarCenter` projection, and multi-scale `AdamW` / Diagonal-Fisher + live `STE(Theta_t)` outer
//! loop (`ADR-0030`, `REQ-5.6`, `ref[train.pipeline.backbone-trajectory-opt]`,
//! `ref[train.pipeline.nested-varpro-schur]`, `ref[train.pipeline.control-projection-fit]`).

use dnam_kernels::SONA_V5_FEATURES_PER_STRIP;
use dnam_vm::Tier;
use dnam_vm::bin::ControlBusV5Wire;

use crate::control::gra_bibo::{
    GraBiboProjectionBounds, GraBiboProjectionReport, project_control_bus_v5_wire_bibo,
};
use crate::error::TrainError;
use crate::linalg::adamw::{AdamWConfig, AdamWState, cosine_lr_with_warmup};
use crate::perceptual::loss::UattLossWeights;
use crate::runner::parallel::{ParallelRunnerConfig, deterministic_map_ordered};
use crate::solver::booster::{
    TierParamMask, enforce_lower_tier_lock, pack_tier_grads, pack_tier_params,
    snap_tier_to_exact_wire, tier_new_strip_range, tier_new_t_refl_range, unpack_tier_params,
};
use crate::solver::eval::{
    LowerTierStripCache, SonaV5EvalConfig, SonaV5EvalGrads, eval_v5_model_forward_cached,
    extract_v5_basis_matrix_1x_cached,
};
use crate::solver::gra::packing::{
    pack_gra_static_grads, pack_gra_static_params, pack_strip_ctrl_grads, pack_strip_ctrl_params,
    unpack_gra_static_params, unpack_strip_ctrl_params,
};
use crate::solver::gra::{
    GraControlStem, GraGradsF64, GraParamsF64, GraRowPartitionMask, LowerTierTrajectoryCache,
    StripCtrlGradsF64, apply_gra_81_ctrl_latch_into, eval_gra_static_forward_f64,
    eval_v5_gra_3khz_trajectory_forward_cached, eval_v5_gra_3khz_trajectory_uatt_and_grads_cached,
    eval_v5_gra_stationary_uatt_and_grads_cached, preserve_full_rank_strip0_latent_basis,
};
use crate::solver::model::{SONA_V5_STRIPS_ULTRA, SonaV5ModelF64, StereoTrainingPairs};
use crate::solver::pooled::{
    PooledTpqMask, TpqCoordKind, has_wet_op_t_output, pack_pooled_tpq_grads,
    pack_pooled_tpq_params, unpack_pooled_tpq_params,
};
use crate::solver::varpro::{VarProConfig, solve_alternating_monic_varpro, tier_basis_dim};

use super::multiscale::{
    MultiScaleWindowConfig, PreparedMultiScaleStem, select_deterministic_minibatch,
};

/// Dual-horizon (`macro`, `transient`) frozen lower-tier caches for one prepared stem (`t >= 1`).
pub(super) struct DualHorizonStemCache {
    pub(super) macro_stat: Option<LowerTierStripCache>,
    pub(super) transient_stat: Option<LowerTierStripCache>,
    pub(super) macro_traj: Option<LowerTierTrajectoryCache>,
    pub(super) transient_traj: Option<LowerTierTrajectoryCache>,
}

impl DualHorizonStemCache {
    #[inline]
    pub(super) const fn empty() -> Self {
        Self {
            macro_stat: None,
            transient_stat: None,
            macro_traj: None,
            transient_traj: None,
        }
    }

    #[inline]
    pub(super) fn stat_for(&self, use_macro: bool) -> Option<&LowerTierStripCache> {
        if use_macro {
            self.macro_stat.as_ref()
        } else {
            self.transient_stat.as_ref()
        }
    }

    #[inline]
    pub(super) fn traj_for(&self, use_macro: bool) -> Option<&LowerTierTrajectoryCache> {
        if use_macro {
            self.macro_traj.as_ref()
        } else {
            self.transient_traj.as_ref()
        }
    }
}

/// Unified parameter & gradient codec for tier `t` (`Lite`, `Full`, `Pro`, or `Ultra`), strictly
/// locking lower tiers `< t` and frozen `ControlBusV5Wire` rows at `0-ULP`.
#[derive(Clone, Copy, Debug)]
pub(super) struct TierJointCodec {
    pub(super) tier: Tier,
    pub(super) tier_mask: TierParamMask,
    pub(super) tpq_mask: PooledTpqMask,
    pub(super) row_mask: GraRowPartitionMask,
    pub(super) include_readout_and_g_di: bool,
    pub(super) include_refl_gains: bool,
}

impl TierJointCodec {
    pub(super) fn for_tier(
        model: &SonaV5ModelF64,
        tier: Tier,
        is_stereo: bool,
        opt_acoustic: bool,
        macro_frames: usize,
    ) -> Self {
        let tier_mask = TierParamMask {
            tier,
            is_stereo,
            opt_acoustic,
        };
        let mut tpq_mask = PooledTpqMask::from_model(model, tier, is_stereo, macro_frames);
        if tier != Tier::Lite {
            let t = tier.index();
            let q_bit = 1_u8 << t;
            tpq_mask.opt_p = false;
            tpq_mask.has_op_p_gain = false;
            tpq_mask.active_phasors_mask = 0;
            tpq_mask.active_quads_mask &= q_bit;
            tpq_mask.quad_lfo_mask &= q_bit;
            tpq_mask.quad_damp_mask &= q_bit;
            tpq_mask.quad_ramp_mask &= q_bit;
            tpq_mask.opt_g_di_with_t = false;
            tpq_mask.has_op_t_gain = false;
            tpq_mask.active_opt_to_lr_mask &= 0x000F_u16 << (4 * t);
            tpq_mask.has_quad_uin_send = false;
            tpq_mask.has_d0_front = false;
            tpq_mask.d0_sense_mask = 0;
            tpq_mask.q_has_pre_mix = false;
            tpq_mask.q_has_post_mix = false;
            tpq_mask.q_has_zoh_rate = false;
            tpq_mask.q_has_beta_q = false;
            tpq_mask.q_has_gamma_bc = false;
        }
        Self {
            tier,
            tier_mask,
            tpq_mask,
            row_mask: GraRowPartitionMask::for_tier(tier),
            include_readout_and_g_di: true,
            include_refl_gains: opt_acoustic,
        }
    }

    pub(super) fn pack_params(
        &self,
        model: &SonaV5ModelF64,
        gra: &GraParamsF64,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let (mut theta, mut lo, mut hi) = pack_tier_params(model, self.tier_mask);
        let (tpq_x, tpq_lo, tpq_hi, _) = pack_pooled_tpq_params(model, self.tpq_mask);
        theta.extend_from_slice(&tpq_x);
        lo.extend_from_slice(&tpq_lo);
        hi.extend_from_slice(&tpq_hi);

        if self.include_readout_and_g_di {
            for s in tier_new_strip_range(self.tier) {
                for ch in 0..2 {
                    theta.extend_from_slice(&model.strips[s].w_ro_lr[ch]);
                    lo.resize(theta.len(), -64.0);
                    hi.resize(theta.len(), 64.0);
                }
            }
            if self.tier == Tier::Lite && !self.tpq_mask.opt_g_di_with_t {
                theta.extend_from_slice(&model.g_di_lr);
                lo.resize(theta.len(), -4.0);
                hi.resize(theta.len(), 4.0);
            }
        }
        if self.include_refl_gains {
            for r in tier_new_t_refl_range(self.tier) {
                let tap = &model.t_reflections[r];
                if tap.delay_samples_48k > 0.0 {
                    theta.push(tap.gain_l);
                    lo.push(-1.5);
                    hi.push(1.5);
                    if self.tier_mask.is_stereo {
                        theta.push(tap.gain_r);
                        lo.push(-1.5);
                        hi.push(1.5);
                    }
                }
            }
        }

        let pre_ctrl = theta.len();
        for s in tier_new_strip_range(self.tier) {
            pack_strip_ctrl_params(&model.strips[s], &mut theta);
        }
        lo.resize(theta.len(), -16.0);
        hi.resize(theta.len(), 16.0);
        let _ = pre_ctrl;

        let pre_gra = theta.len();
        pack_gra_static_params(gra, &mut theta);
        lo.resize(theta.len(), -16.0);
        hi.resize(theta.len(), 16.0);
        let _ = pre_gra;

        (theta, lo, hi)
    }

    pub(super) fn unpack_params(
        &self,
        model: &mut SonaV5ModelF64,
        gra: &mut GraParamsF64,
        locked_base: &SonaV5ModelF64,
        frozen_base_gra: &GraParamsF64,
        theta: &[f64],
    ) {
        let tier_dim = pack_tier_params(model, self.tier_mask).0.len();
        unpack_tier_params(model, self.tier_mask, &theta[..tier_dim]);
        let mut cursor = tier_dim;

        let tpq_dim = pack_pooled_tpq_params(model, self.tpq_mask).0.len();
        if tpq_dim > 0 {
            unpack_pooled_tpq_params(model, self.tpq_mask, &theta[cursor..cursor + tpq_dim]);
            cursor += tpq_dim;
        }

        if self.include_readout_and_g_di {
            for s in tier_new_strip_range(self.tier) {
                for ch in 0..2 {
                    model.strips[s].w_ro_lr[ch]
                        .copy_from_slice(&theta[cursor..cursor + SONA_V5_FEATURES_PER_STRIP]);
                    cursor += SONA_V5_FEATURES_PER_STRIP;
                }
                if !self.tier_mask.is_stereo {
                    let sym = model.strips[s].w_ro_lr[0];
                    model.strips[s].w_ro_lr[1] = sym;
                }
            }
            if self.tier == Tier::Lite && !self.tpq_mask.opt_g_di_with_t {
                model.g_di_lr = [theta[cursor], theta[cursor + 1]];
                if !self.tier_mask.is_stereo {
                    let g_sym = 0.5 * (model.g_di_lr[0] + model.g_di_lr[1]);
                    model.g_di_lr = [g_sym, g_sym];
                }
                cursor += 2;
            }
        }
        if self.include_refl_gains {
            for r in tier_new_t_refl_range(self.tier) {
                if model.t_reflections[r].delay_samples_48k > 0.0 {
                    let gl = theta[cursor];
                    cursor += 1;
                    let gr = if self.tier_mask.is_stereo {
                        let v = theta[cursor];
                        cursor += 1;
                        v
                    } else {
                        gl
                    };
                    model.t_reflections[r].gain_l = gl;
                    model.t_reflections[r].gain_r = gr;
                }
            }
        }

        for s in tier_new_strip_range(self.tier) {
            unpack_strip_ctrl_params(&mut model.strips[s], theta, &mut cursor);
            if !self.tier_mask.is_stereo {
                for k in 0..dnam_vm::control::gra::GRA_Z_HEAD_DIM {
                    let sym = model.strips[s].w_ro_head[k][0];
                    model.strips[s].w_ro_head[k][1] = sym;
                }
            }
        }
        unpack_gra_static_params(gra, theta, &mut cursor);
        debug_assert_eq!(cursor, theta.len());

        if self.tier != Tier::Lite {
            enforce_lower_tier_lock(model, locked_base, self.tier);
        } else {
            preserve_full_rank_strip0_latent_basis(&mut model.strips[0]);
        }
        self.row_mask.restore_frozen_params(gra, frozen_base_gra);
    }

    pub(super) fn pack_grads(
        &self,
        m_shadow: &SonaV5ModelF64,
        gra_shadow: &GraParamsF64,
        base_grads: &SonaV5EvalGrads,
        strip_ctrl_grads: &[StripCtrlGradsF64; SONA_V5_STRIPS_ULTRA],
        gra_grads: &GraGradsF64,
    ) -> Vec<f64> {
        let mut g = pack_tier_grads(m_shadow, base_grads, self.tier_mask);
        let g_tpq = pack_pooled_tpq_grads(m_shadow, base_grads, self.tpq_mask);
        g.extend_from_slice(&g_tpq);

        if self.include_readout_and_g_di {
            for s in tier_new_strip_range(self.tier) {
                if self.tier_mask.is_stereo {
                    g.extend_from_slice(&base_grads.strips[s].w_ro_lr[0]);
                    g.extend_from_slice(&base_grads.strips[s].w_ro_lr[1]);
                } else {
                    for f in 0..SONA_V5_FEATURES_PER_STRIP {
                        let tot = 0.5
                            * (base_grads.strips[s].w_ro_lr[0][f]
                                + base_grads.strips[s].w_ro_lr[1][f]);
                        g.push(tot);
                    }
                    let start = g.len() - SONA_V5_FEATURES_PER_STRIP;
                    g.extend_from_within(start..);
                }
            }
            if self.tier == Tier::Lite && !self.tpq_mask.opt_g_di_with_t {
                if self.tier_mask.is_stereo {
                    g.extend_from_slice(&base_grads.g_di_lr);
                } else {
                    let gd = 0.5 * (base_grads.g_di_lr[0] + base_grads.g_di_lr[1]);
                    g.extend_from_slice(&[gd, gd]);
                }
            }
        }
        if self.include_refl_gains {
            for r in tier_new_t_refl_range(self.tier) {
                if m_shadow.t_reflections[r].delay_samples_48k > 0.0 {
                    if self.tier_mask.is_stereo {
                        g.push(base_grads.t_reflections[r].gain_l);
                        g.push(base_grads.t_reflections[r].gain_r);
                    } else {
                        g.push(
                            base_grads.t_reflections[r].gain_l + base_grads.t_reflections[r].gain_r,
                        );
                    }
                }
            }
        }

        for s in tier_new_strip_range(self.tier) {
            pack_strip_ctrl_grads(&strip_ctrl_grads[s], &mut g);
        }
        let mut masked_gg = gra_grads.clone();
        self.row_mask.mask_gra_grads(&mut masked_gg);
        pack_gra_static_grads(
            &masked_gg,
            gra_shadow.xi_dim,
            gra_shadow.has_rat_direct,
            &mut g,
        );
        g
    }
}

/// Projects `[W_ro,t, G_di]` on `StarCenter` (`GRA(0) === 0`) via `< 1 ms` Block-Triangular
/// `[30, 58, 114, 226]` `VarPro` Cholesky, accounting for any active `Op-T` `TransportQuad` wet
/// contribution via a Picard residual subtraction and accepting strictly non-degrading updates.
#[allow(clippy::too_many_arguments)]
pub(super) fn project_star_center_varpro_picard(
    model: &mut SonaV5ModelF64,
    locked_base: &SonaV5ModelF64,
    star_stem: &GraControlStem<'_>,
    star_prep: &PreparedMultiScaleStem,
    eval_cfg: &SonaV5EvalConfig,
    lower_cache: Option<&LowerTierStripCache>,
    vp_cfg: &VarProConfig,
    force_accept_if_zero: bool,
) -> Result<bool, TrainError> {
    let tier = eval_cfg.tier;
    let rng = star_prep.macro_range.clone();
    let dl = &star_stem.dry_l[rng.clone()];
    let dr = &star_stem.dry_r[rng.clone()];
    let tl = &star_stem.target_l[rng.clone()];
    let tr = &star_stem.target_r[rng];
    let n = dl.len();

    let all_new_ro_zero = tier_new_strip_range(tier).all(|s| {
        model.strips[s]
            .w_ro_lr
            .iter()
            .flatten()
            .all(|&v| v.abs() == 0.0)
    }) && (tier != Tier::Lite
        || model.g_di_lr.iter().all(|&v| v.abs() == 0.0));

    let fwd_before = eval_v5_model_forward_cached(model, dl, dr, eval_cfg, lower_cache)?;
    let loss_before = {
        let mut uatt = star_prep.lock_uatt(true);
        uatt.eval_and_adjoint(
            &fwd_before.out_l,
            &fwd_before.out_r,
            &UattLossWeights::default(),
            None,
            None,
        )?
        .total
    };

    let mut cand = model.clone();
    let active_q = SonaV5ModelF64::tier_transport_quad_count(tier);
    let any_wet_q = cand.transport_quads[..active_q]
        .iter()
        .any(has_wet_op_t_output);

    let (adj_tl, adj_tr) = if any_wet_q && !all_new_ro_zero {
        let mut no_q = cand.clone();
        for q in &mut no_q.transport_quads[..active_q] {
            q.wet_tap_l = [0.0; 4];
            q.wet_tap_r = [0.0; 4];
        }
        let fwd_no_q = eval_v5_model_forward_cached(&no_q, dl, dr, eval_cfg, lower_cache)?;
        let sub_l: Vec<f64> = (0..n)
            .map(|i| tl[i] - (fwd_before.out_l[i] - fwd_no_q.out_l[i]))
            .collect();
        let sub_r: Vec<f64> = (0..n)
            .map(|i| tr[i] - (fwd_before.out_r[i] - fwd_no_q.out_r[i]))
            .collect();
        (sub_l, sub_r)
    } else {
        (tl.to_vec(), tr.to_vec())
    };

    let phi = extract_v5_basis_matrix_1x_cached(&cand, dl, dr, eval_cfg, lower_cache)?;
    let _ = solve_alternating_monic_varpro(
        &mut cand,
        &phi,
        StereoTrainingPairs {
            in_l: dl,
            in_r: dr,
            target_l: &adj_tl,
            target_r: &adj_tr,
        },
        eval_cfg,
        vp_cfg,
        false,
    )?;
    if tier != Tier::Lite {
        enforce_lower_tier_lock(&mut cand, locked_base, tier);
    }

    let fwd_after = eval_v5_model_forward_cached(&cand, dl, dr, eval_cfg, lower_cache)?;
    let loss_after = {
        let mut uatt = star_prep.lock_uatt(true);
        uatt.eval_and_adjoint(
            &fwd_after.out_l,
            &fwd_after.out_r,
            &UattLossWeights::default(),
            None,
            None,
        )?
        .total
    };

    if (force_accept_if_zero && all_new_ro_zero && loss_after.is_finite())
        || (loss_after.is_finite() && loss_after < loss_before)
    {
        *model = cand;
        Ok(true)
    } else {
        Ok(false)
    }
}

/// Configuration for [`run_tier_multiscale_bilevel_adamw`].
pub(super) struct TierBilevelOptInput<'a> {
    pub(super) codec: TierJointCodec,
    pub(super) locked_base: &'a SonaV5ModelF64,
    pub(super) frozen_base_gra: &'a GraParamsF64,
    pub(super) frozen_wire_opt: Option<ControlBusV5Wire>,
    pub(super) stems: &'a [GraControlStem<'a>],
    pub(super) prepared: &'a [PreparedMultiScaleStem],
    pub(super) stem_caches: &'a [DualHorizonStemCache],
    pub(super) eval_cfg: SonaV5EvalConfig,
    pub(super) win_cfg: MultiScaleWindowConfig,
    pub(super) vp_cfg: VarProConfig,
    pub(super) steps: usize,
    pub(super) ste_polish_steps: usize,
    pub(super) varpro_refresh_interval: usize,
    pub(super) lr: f64,
    pub(super) weight_decay: f64,
    pub(super) star_center_weight: f64,
    pub(super) parallel: ParallelRunnerConfig,
}

/// Output of [`run_tier_multiscale_bilevel_adamw`].
pub(super) struct TierBilevelOptOutput {
    pub(super) model: SonaV5ModelF64,
    pub(super) gra: GraParamsF64,
    pub(super) control_bus_wire: ControlBusV5Wire,
    pub(super) bibo_report: GraBiboProjectionReport,
    pub(super) initial_macro_loss: f64,
    pub(super) final_macro_loss: f64,
}

fn snap_wire_for_eval(
    model: &SonaV5ModelF64,
    gra: &GraParamsF64,
    inp: &TierBilevelOptInput<'_>,
    bounds: &GraBiboProjectionBounds,
) -> Result<
    (
        SonaV5ModelF64,
        GraParamsF64,
        ControlBusV5Wire,
        GraBiboProjectionReport,
    ),
    TrainError,
> {
    let mut wm = model.clone();
    if inp.codec.tier != Tier::Lite {
        enforce_lower_tier_lock(&mut wm, inp.locked_base, inp.codec.tier);
    } else {
        preserve_full_rank_strip0_latent_basis(&mut wm.strips[0]);
    }
    snap_tier_to_exact_wire(&mut wm, inp.codec.tier)?;
    if inp.codec.tier != Tier::Lite {
        enforce_lower_tier_lock(&mut wm, inp.locked_base, inp.codec.tier);
    }

    let mut wg = gra.clone();
    inp.codec
        .row_mask
        .restore_frozen_params(&mut wg, inp.frozen_base_gra);
    let _ = wg.project_bibo_in_place(bounds, Some(&wm.controls));
    inp.codec
        .row_mask
        .restore_frozen_params(&mut wg, inp.frozen_base_gra);

    let mut wire = wg.to_wire()?;
    let _ = project_control_bus_v5_wire_bibo(&mut wire, bounds, Some(&wm.controls))?;
    let base_w = inp.frozen_wire_opt.unwrap_or(wire);
    inp.codec.row_mask.restore_frozen_wire(&mut wire, &base_w);
    let bibo = project_control_bus_v5_wire_bibo(&mut wire, bounds, Some(&wm.controls))?;
    if inp.codec.row_mask.freeze_shared_trunk
        && let Some(fw) = inp.frozen_wire_opt
    {
        inp.codec.row_mask.restore_frozen_wire(&mut wire, &fw);
    }
    let decoded_gra = GraParamsF64::from_wire(&wire)?;
    *wm.control_bus = wire;
    Ok((wm, decoded_gra, wire, bibo))
}

/// Evaluates the macro-window weighted `8-Domain UATT` dataset objective **forward-only**
/// (`None, None` adjoints — zero reverse-mode UATT VJP or DSP chunked-BPTT overhead).
fn eval_macro_dataset_loss(
    eval_m: &SonaV5ModelF64,
    eval_gra: &GraParamsF64,
    inp: &TierBilevelOptInput<'_>,
) -> Result<f64, TrainError> {
    let losses = deterministic_map_ordered(inp.prepared.len(), inp.parallel, |k| {
        let p = &inp.prepared[k];
        let s = &inp.stems[p.stem_idx];
        let rng = p.macro_range.clone();
        let dl = &s.dry_l[rng.clone()];
        let dr = &s.dry_r[rng];
        let mut uatt = p.lock_uatt(true);
        let cache = inp.stem_caches.get(k);
        if p.is_sweep
            && let Some(xi_ticks) = p.sweep_ticks_for(true)
        {
            let (ol, or) = eval_v5_gra_3khz_trajectory_forward_cached(
                eval_m,
                eval_gra,
                xi_ticks,
                dl,
                dr,
                &inp.eval_cfg,
                true,
                cache.and_then(|c| c.traj_for(true)),
            )?;
            let bd = uatt.eval_and_adjoint(&ol, &or, &p.uatt_weights, None, None)?;
            Ok(bd.total)
        } else {
            let (_, gra_81) = eval_gra_static_forward_f64(eval_gra, &p.xi);
            let mut eff_m = eval_m.clone();
            let mut eff_c = inp.eval_cfg;
            apply_gra_81_ctrl_latch_into(eval_m, &inp.eval_cfg, &gra_81, &mut eff_m, &mut eff_c);
            let fwd = eval_v5_model_forward_cached(
                &eff_m,
                dl,
                dr,
                &eff_c,
                cache.and_then(|c| c.stat_for(true)),
            )?;
            let bd = uatt.eval_and_adjoint(&fwd.out_l, &fwd.out_r, &p.uatt_weights, None, None)?;
            Ok(bd.total)
        }
    })?;
    let mut tot = 0.0_f64;
    let mut wsum = 0.0_f64;
    for (p, l) in inp.prepared.iter().zip(losses) {
        let w = if p.is_star_center {
            p.stem_weight * inp.star_center_weight
        } else {
            p.stem_weight
        };
        if w > 0.0 && l.is_finite() {
            tot += w * l;
            wsum += w;
        }
    }
    Ok(if wsum > 0.0 { tot / wsum } else { 0.0 })
}

/// Runs multi-scale minibatch Diagonal-Fisher / `AdamW` outer optimization for tier `t`,
/// interleaved with `< 1 ms` Block-Triangular `VarPro` `StarCenter` projections, `< 5 us` `O(P+M)`
/// BIBO projections, and terminal wire-snapped `STE(Theta_t)` steps.
pub(super) fn run_tier_multiscale_bilevel_adamw(
    mut model: SonaV5ModelF64,
    mut gra: GraParamsF64,
    inp: &TierBilevelOptInput<'_>,
) -> Result<TierBilevelOptOutput, TrainError> {
    let bounds = GraBiboProjectionBounds::from_v5_model(&model);
    let (mut best_wm, mut best_wg, mut best_wire, mut best_bibo) =
        snap_wire_for_eval(&model, &gra, inp, &bounds)?;
    let initial_macro_loss = eval_macro_dataset_loss(&best_wm, &best_wg, inp)?;
    let mut best_macro_loss = initial_macro_loss;

    let total_steps = inp.steps.saturating_add(inp.ste_polish_steps);
    if total_steps == 0 || inp.prepared.is_empty() {
        return Ok(TierBilevelOptOutput {
            model: best_wm,
            gra: best_wg,
            control_bus_wire: best_wire,
            bibo_report: best_bibo,
            initial_macro_loss,
            final_macro_loss: best_macro_loss,
        });
    }

    let star_pos = inp.prepared.iter().position(|p| p.is_star_center);
    let (mut theta, lo, hi) = inp.codec.pack_params(&model, &gra);
    if theta.is_empty() {
        return Ok(TierBilevelOptOutput {
            model: best_wm,
            gra: best_wg,
            control_bus_wire: best_wire,
            bibo_report: best_bibo,
            initial_macro_loss,
            final_macro_loss: best_macro_loss,
        });
    }
    let tier_dim = pack_tier_params(&model, inp.codec.tier_mask).0.len();
    let (_, _, _, tpq_kinds) = pack_pooled_tpq_params(&model, inp.codec.tpq_mask);
    let osc_indices: Vec<usize> = tpq_kinds
        .iter()
        .enumerate()
        .filter_map(|(k, &kind)| {
            (kind == TpqCoordKind::OscillatoryRateOrLag).then_some(tier_dim + k)
        })
        .collect();

    let mut adam = AdamWState::new(theta.len());
    let adam_cfg = AdamWConfig {
        beta1: 0.9,
        beta2: 0.99,
        eps: 1.0e-8,
        lr_max: inp.lr,
        lr_min: inp.lr * 0.12,
        warmup_steps: (total_steps / 8).min(3),
        weight_decay: inp.weight_decay,
        grad_clip_norm: 10.0,
    };
    let ste_start = inp.steps;

    for step in 0..total_steps {
        let ste = step >= ste_start;
        let use_macro = inp.win_cfg.is_macro_step(step, total_steps, ste);
        let mb = select_deterministic_minibatch(inp.prepared, step, inp.win_cfg.minibatch_stems);

        let (eval_m, eval_gra, cur_wire_opt) = if ste {
            let (wm, wg, w, b) = snap_wire_for_eval(&model, &gra, inp, &bounds)?;
            (wm, wg, Some((w, b)))
        } else {
            (model.clone(), gra.clone(), None)
        };

        let mb_evals = deterministic_map_ordered(mb.len(), inp.parallel, |m_i| {
            let k = mb[m_i];
            let p = &inp.prepared[k];
            let s = &inp.stems[p.stem_idx];
            let rng = p.range_for(use_macro);
            let dl = &s.dry_l[rng.clone()];
            let dr = &s.dry_r[rng];
            let mut uatt = p.lock_uatt(use_macro);
            let cache = inp.stem_caches.get(k);
            if p.is_sweep
                && let Some(xi_ticks) = p.sweep_ticks_for(use_macro)
            {
                let out = eval_v5_gra_3khz_trajectory_uatt_and_grads_cached(
                    &eval_m,
                    &eval_gra,
                    xi_ticks,
                    dl,
                    dr,
                    &inp.eval_cfg,
                    use_macro || p.transient_range.start == 0,
                    &mut uatt,
                    &p.uatt_weights,
                    cache.and_then(|c| c.traj_for(use_macro)),
                )?;
                let g = inp.codec.pack_grads(
                    &model,
                    &gra,
                    &out.base_model_grads,
                    &out.strip_ctrl_grads,
                    &out.gra_grads,
                );
                Ok((out.loss.total, g))
            } else {
                let out = eval_v5_gra_stationary_uatt_and_grads_cached(
                    &eval_m,
                    &eval_gra,
                    &p.xi,
                    dl,
                    dr,
                    &inp.eval_cfg,
                    &mut uatt,
                    &p.uatt_weights,
                    cache.and_then(|c| c.stat_for(use_macro)),
                )?;
                let g = inp.codec.pack_grads(
                    &model,
                    &gra,
                    &out.base_model_grads,
                    &out.strip_ctrl_grads,
                    &out.gra_grads,
                );
                Ok((out.loss.total, g))
            }
        })?;

        let mut agg_grad = vec![0.0_f64; theta.len()];
        let mut tot_loss = 0.0_f64;
        let mut tot_w = 0.0_f64;
        for (m_i, (loss_k, gk)) in mb_evals.into_iter().enumerate() {
            let p = &inp.prepared[mb[m_i]];
            let w = if p.is_star_center {
                p.stem_weight * inp.star_center_weight
            } else {
                p.stem_weight
            };
            if w <= 0.0 || !loss_k.is_finite() {
                continue;
            }
            tot_loss += w * loss_k;
            tot_w += w;
            for (dst, &gv) in agg_grad.iter_mut().zip(gk.iter()) {
                if gv.is_finite() {
                    *dst += w * gv;
                }
            }
        }
        let inv_w = if tot_w > 0.0 { 1.0 / tot_w } else { 1.0 };
        let mean_mb_loss = tot_loss * inv_w;

        if ste
            && use_macro
            && mb.len() == inp.prepared.len()
            && mean_mb_loss.is_finite()
            && mean_mb_loss < best_macro_loss
            && let Some((w, b)) = cur_wire_opt
        {
            best_macro_loss = mean_mb_loss;
            best_wm = eval_m;
            best_wg = eval_gra;
            best_wire = w;
            best_bibo = b;
        }

        for gv in &mut agg_grad {
            *gv *= inv_w;
        }
        // Multi-scale separation of timescales: oscillatory LFO/delay coordinates (`<= 16 Hz`
        // `phasor_freq_hz`, `lfo_rate_hz`, `delay_samples`) are aliased on `4,096`-frame (`85 ms`)
        // transient tiles (`sin(2*pi*f*t) ~ 2*pi*f*t`), so they step strictly on `32,768+`-frame
        // causal macro windows (`use_macro == true`) with fine `0.15x` basin damping.
        if !use_macro {
            for &idx in &osc_indices {
                agg_grad[idx] = 0.0;
            }
        }
        let saved_osc: Vec<(usize, f64)> =
            osc_indices.iter().map(|&idx| (idx, theta[idx])).collect();
        let lr_t =
            cosine_lr_with_warmup(step, total_steps, &adam_cfg) * if ste { 0.45 } else { 1.0 };
        adam.step_u(&mut theta, &mut agg_grad, lr_t, &adam_cfg, None);
        let osc_step_scale = if use_macro { 0.15 } else { 0.0 };
        for (idx, prev_v) in saved_osc {
            theta[idx] = prev_v + osc_step_scale * (theta[idx] - prev_v);
        }
        for ((v, &l), &h) in theta.iter_mut().zip(lo.iter()).zip(hi.iter()) {
            *v = v.clamp(l, h);
        }
        inp.codec.unpack_params(
            &mut model,
            &mut gra,
            inp.locked_base,
            inp.frozen_base_gra,
            &theta,
        );
        let _ = gra.project_bibo_in_place(&bounds, Some(&model.controls));
        inp.codec
            .row_mask
            .restore_frozen_params(&mut gra, inp.frozen_base_gra);

        if !ste
            && inp.varpro_refresh_interval > 0
            && (step + 1).is_multiple_of(inp.varpro_refresh_interval)
            && let Some(sp) = star_pos
        {
            let star_prep = &inp.prepared[sp];
            let star_stem = &inp.stems[star_prep.stem_idx];
            let star_cache = inp.stem_caches.get(sp).and_then(|c| c.stat_for(true));
            let _ = project_star_center_varpro_picard(
                &mut model,
                inp.locked_base,
                star_stem,
                star_prep,
                &inp.eval_cfg,
                star_cache,
                &inp.vp_cfg,
                false,
            )?;
        }

        theta = inp.codec.pack_params(&model, &gra).0;

        if step + 1 == ste_start || step + 1 == total_steps {
            let (wm, wg, w, b) = snap_wire_for_eval(&model, &gra, inp, &bounds)?;
            let macro_l = eval_macro_dataset_loss(&wm, &wg, inp)?;
            if macro_l.is_finite() && macro_l < best_macro_loss {
                best_macro_loss = macro_l;
                best_wm = wm;
                best_wg = wg;
                best_wire = w;
                best_bibo = b;
            }
        }
    }

    let _ = tier_basis_dim(inp.codec.tier);
    Ok(TierBilevelOptOutput {
        model: best_wm,
        gra: best_wg,
        control_bus_wire: best_wire,
        bibo_report: best_bibo,
        initial_macro_loss,
        final_macro_loss: best_macro_loss,
    })
}
