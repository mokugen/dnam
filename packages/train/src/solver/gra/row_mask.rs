//! Row-partitioned `81`-target [`ControlBusV5Wire`] (`GRA(u)`) parameter/gradient masks across
//! nested quality tiers (`t = 0` `Lite` full-rank orthogonal `z_stage[0..16]` & `z_head[0..8]`
//! preservation with upper-tier `g_strip[1..8]` / `op_t_q[4..16]` zero-lock; `t >= 1` `Full..Ultra`
//! frozen shared trunk & lower rows with tier-exclusive `g_strip[tier_new_strip_range(t)]` &
//! `op_t_q[4t..4t+4]` row fitting + `< 5 us` `O(P + M)` BIBO projection; `ADR-0030`, `REQ-5.6`,
//! `ref[dsp.ctrl.gra.rational-and-entmax]`, `ref[train.pipeline.control-projection-fit]`).

use core::ops::Range;

use dnam_kernels::{SONA_V5_CELLS_PER_STRIP, SONA_V5_FEATURES_PER_STRIP, SONA_V5_STAGES_L};
use dnam_vm::Tier;
use dnam_vm::bin::ControlBusV5Wire;
use dnam_vm::control::gra::{
    GRA_MAX_M, GRA_OFF_G_STRIP, GRA_OFF_OP_T_Q, GRA_OFF_Z_HEAD, GRA_OFF_Z_STAGE, GRA_OUT_DELTA_DIM,
    GRA_Z_HEAD_DIM,
};

use crate::solver::booster::tier_new_strip_range;
use crate::solver::model::SonaV5StripF64;

use super::{GraGradsF64, GraParamsF64};

/// Row-partitioned parameter and gradient mask over the `81`-row `ControlBusV5Wire` (`GRA(u)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraRowPartitionMask {
    /// Target tier `t` (`Lite`, `Full`, `Pro`, or `Ultra`).
    pub tier: Tier,
    /// When `true` (`t >= 1`), freezes the shared `GRA` trunk (`w_in`, `w_g`, `w_v`, `w_o`,
    /// `w_den`, `w_num`, scalars, and Stage-4 LFO/envelope trunk) so frozen lower-tier rows stay
    /// `0-ULP` invariant across AdamW steps and `< 5 us` BIBO wire projection.
    pub freeze_shared_trunk: bool,
    /// Per-output-row unlock flags (`true` = row `o in 0..81` is fitted at `tier`).
    pub active_rows: [bool; GRA_OUT_DELTA_DIM],
    /// Inclusive start strip index for unlocked local `ControlBus` modulation bases (`z_stage_*`, `w_ro_head`).
    pub strip_ctrl_start: usize,
    /// Exclusive end strip index for unlocked local `ControlBus` modulation bases (`z_stage_*`, `w_ro_head`).
    pub strip_ctrl_end: usize,
}

impl GraRowPartitionMask {
    /// Constructs the canonical tier-partitioned `81`-row mask for `tier`:
    /// - `Tier::Lite` (`t = 0`): unlocks shared trunk, `stage_targets[0..32]`, `slot31_r` (`32`),
    ///   `z_stage[0..16]` (`33..49`), `z_head[0..8]` (`49..57`), `g_strip[0]` (`57`), and
    ///   `op_t_q[0..4]` (`65..69`), while zero-locking `g_strip[1..8]` and `op_t_q[4..16]`.
    /// - `Tier::Full` / `Pro` / `Ultra` (`t in 1..=3`): freezes shared trunk and all lower-tier
    ///   rows at `0-ULP`, unlocking ONLY tier-exclusive `g_strip[tier_new_strip_range(tier)]` and
    ///   `op_t_q[4*t..4*t+4]`.
    #[must_use]
    pub fn for_tier(tier: Tier) -> Self {
        let mut active_rows = [false; GRA_OUT_DELTA_DIM];
        let strip_range = tier_new_strip_range(tier);
        let t = tier.index();
        if tier == Tier::Lite {
            for r in 0..GRA_OFF_G_STRIP {
                active_rows[r] = true;
            }
            active_rows[GRA_OFF_G_STRIP] = true;
            for r in GRA_OFF_OP_T_Q..GRA_OFF_OP_T_Q + 4 {
                active_rows[r] = true;
            }
            Self {
                tier,
                freeze_shared_trunk: false,
                active_rows,
                strip_ctrl_start: strip_range.start,
                strip_ctrl_end: strip_range.end,
            }
        } else {
            for s in strip_range.clone() {
                active_rows[GRA_OFF_G_STRIP + s] = true;
            }
            let q_base = GRA_OFF_OP_T_Q + 4 * t;
            for r in q_base..q_base + 4 {
                active_rows[r] = true;
            }
            Self {
                tier,
                freeze_shared_trunk: true,
                active_rows,
                strip_ctrl_start: strip_range.start,
                strip_ctrl_end: strip_range.end,
            }
        }
    }

    /// Returns the unlocked strip modulation range `strip_ctrl_start..strip_ctrl_end`.
    #[inline]
    #[must_use]
    pub const fn strip_ctrl_range(&self) -> Range<usize> {
        self.strip_ctrl_start..self.strip_ctrl_end
    }

    /// Returns the count of unlocked `GRA` output rows (`62` on `Lite`, `5` on `Full`,
    /// `6` on `Pro`, `8` on `Ultra`).
    #[inline]
    #[must_use]
    pub fn unlocked_row_count(&self) -> usize {
        self.active_rows.iter().filter(|&&b| b).count()
    }

    /// Zeroes gradients on all frozen `GRA` trunk matrices (when `freeze_shared_trunk`) and all
    /// locked output rows `!active_rows[o]`.
    pub fn mask_gra_grads(&self, grads: &mut GraGradsF64) {
        if self.freeze_shared_trunk {
            grads.trust_radius = 0.0;
            grads.anchor_margin = 0.0;
            grads.mat.w_in = [[0.0; 64]; 16];
            grads.mat.w_g = [[0.0; 16]; 16];
            grads.mat.w_v = [[0.0; 16]; 16];
            grads.mat.w_o = [[0.0; 16]; 16];
            grads.mat.w_den = [[0.0; 16]; 8];
            grads.mat.w_num = [[0.0; 16]; 16];
            grads.mat.dyn_gate.w_lfo_base = [0.0; 4];
            grads.mat.dyn_gate.w_knob_lfo = [[0.0; 16]; 4];
            grads.mat.dyn_gate.lfo_rate_knob = [0.0; 16];
            grads.mat.dyn_gate.w_lfo_base_ext = [0.0; 4];
            grads.mat.dyn_gate.w_knob_lfo_ext = [[0.0; 16]; 4];
            grads.mat.dyn_gate.lfo_rate_knobs_ext = [[0.0; 16]; 3];
            grads.mat.dyn_gate.w_env_base = [0.0; 4];
            grads.mat.dyn_gate.w_knob_env = [[0.0; 16]; 4];
            grads.mat.dyn_gate.env_pade_den = [0.0; 4];
        }
        for o in 0..GRA_OUT_DELTA_DIM {
            if !self.active_rows[o] {
                for k in 0..GRA_MAX_M {
                    grads.mat.v_proto[k][o] = 0.0;
                }
                grads.mat.w_rat_direct[o] = [0.0; GRA_MAX_M];
                grads.mat.dyn_gate.dyn_to_out[o] = [0.0; 8];
                grads.mat.dyn_gate.dyn_to_out_lfo_ext[o] = [0.0; 4];
            }
        }
        for o in 0..GRA_OUT_DELTA_DIM {
            grads.mat.v_proto[0][o] = 0.0;
        }
    }

    /// Restores all frozen `GRA` trunk weights and locked output rows (`!active_rows[o]`) from
    /// `frozen_base` to `0-ULP` (preventing decoupled AdamW weight decay from perturbing frozen
    /// coordinates; on `Lite`, locked upper-tier rows `g_strip[1..8]` & `op_t_q[4..16]` are zeroed).
    pub fn restore_frozen_params(&self, gra: &mut GraParamsF64, frozen_base: &GraParamsF64) {
        if self.freeze_shared_trunk {
            gra.active = frozen_base.active;
            gra.xi_dim = frozen_base.xi_dim;
            gra.trust_radius = frozen_base.trust_radius;
            gra.anchor_margin = frozen_base.anchor_margin;
            gra.has_rat_direct = frozen_base.has_rat_direct;
            gra.lfo_base_hz = frozen_base.lfo_base_hz;
            gra.lfo_skew = frozen_base.lfo_skew;
            gra.tank_dry_mix = frozen_base.tank_dry_mix;
            gra.mat.w_in = frozen_base.mat.w_in;
            gra.mat.w_g = frozen_base.mat.w_g;
            gra.mat.w_v = frozen_base.mat.w_v;
            gra.mat.w_o = frozen_base.mat.w_o;
            gra.mat.w_den = frozen_base.mat.w_den;
            gra.mat.w_num = frozen_base.mat.w_num;
            gra.mat.dyn_gate.w_lfo_base = frozen_base.mat.dyn_gate.w_lfo_base;
            gra.mat.dyn_gate.w_knob_lfo = frozen_base.mat.dyn_gate.w_knob_lfo;
            gra.mat.dyn_gate.lfo_rate_knob = frozen_base.mat.dyn_gate.lfo_rate_knob;
            gra.mat.dyn_gate.w_lfo_base_ext = frozen_base.mat.dyn_gate.w_lfo_base_ext;
            gra.mat.dyn_gate.w_knob_lfo_ext = frozen_base.mat.dyn_gate.w_knob_lfo_ext;
            gra.mat.dyn_gate.lfo_rate_knobs_ext = frozen_base.mat.dyn_gate.lfo_rate_knobs_ext;
            gra.mat.dyn_gate.w_env_base = frozen_base.mat.dyn_gate.w_env_base;
            gra.mat.dyn_gate.w_knob_env = frozen_base.mat.dyn_gate.w_knob_env;
            gra.mat.dyn_gate.env_pade_den = frozen_base.mat.dyn_gate.env_pade_den;
            gra.mat.dyn_gate.lfo_alpha_up_3k = frozen_base.mat.dyn_gate.lfo_alpha_up_3k;
            gra.mat.dyn_gate.lfo_alpha_dn_3k = frozen_base.mat.dyn_gate.lfo_alpha_dn_3k;
            gra.mat.dyn_gate.lfo_fm_lt = frozen_base.mat.dyn_gate.lfo_fm_lt;
            gra.mat.dyn_gate.lfo_active_mask = frozen_base.mat.dyn_gate.lfo_active_mask;
            gra.mat.dyn_gate.lfo_rate_oct_mask = frozen_base.mat.dyn_gate.lfo_rate_oct_mask;
            gra.mat.dyn_gate.quad_lfo_active = frozen_base.mat.dyn_gate.quad_lfo_active;
        }
        for o in 0..GRA_OUT_DELTA_DIM {
            if !self.active_rows[o] {
                if self.freeze_shared_trunk {
                    for k in 0..GRA_MAX_M {
                        gra.mat.v_proto[k][o] = frozen_base.mat.v_proto[k][o];
                    }
                    gra.mat.w_rat_direct[o] = frozen_base.mat.w_rat_direct[o];
                    gra.mat.dyn_gate.dyn_to_out[o] = frozen_base.mat.dyn_gate.dyn_to_out[o];
                    gra.mat.dyn_gate.dyn_to_out_lfo_ext[o] =
                        frozen_base.mat.dyn_gate.dyn_to_out_lfo_ext[o];
                } else {
                    for k in 0..GRA_MAX_M {
                        gra.mat.v_proto[k][o] = 0.0;
                    }
                    gra.mat.w_rat_direct[o] = [0.0; GRA_MAX_M];
                    gra.mat.dyn_gate.dyn_to_out[o] = [0.0; 8];
                    gra.mat.dyn_gate.dyn_to_out_lfo_ext[o] = [0.0; 4];
                }
            }
        }
        gra.enforce_anchor_invariant();
    }

    /// Restores all frozen `fp16` trunk words and locked output rows (`!active_rows[o]`) directly
    /// on [`ControlBusV5Wire`] to `0-ULP` against `frozen_wire` (preserving per-row `< 5 us` BIBO
    /// validity since BIBO bounds decouple row-by-row over the shared trunk).
    pub fn restore_frozen_wire(&self, wire: &mut ControlBusV5Wire, frozen_wire: &ControlBusV5Wire) {
        use zerocopy::byteorder::little_endian::U16;
        let zero_u16 = U16::new(0);
        if self.freeze_shared_trunk {
            let mut merged = *frozen_wire;
            for o in 0..GRA_OUT_DELTA_DIM {
                if self.active_rows[o] {
                    for k_m1 in 0..(GRA_MAX_M - 1) {
                        merged.v_proto_fp16[k_m1][o] = wire.v_proto_fp16[k_m1][o];
                    }
                    merged.w_rat_direct_fp16[o] = wire.w_rat_direct_fp16[o];
                    merged.dyn_to_out_fp16[o] = wire.dyn_to_out_fp16[o];
                }
            }
            *wire = merged;
        } else {
            for o in 0..GRA_OUT_DELTA_DIM {
                if !self.active_rows[o] {
                    for k_m1 in 0..(GRA_MAX_M - 1) {
                        wire.v_proto_fp16[k_m1][o] = zero_u16;
                    }
                    wire.w_rat_direct_fp16[o] = [zero_u16; GRA_MAX_M];
                    wire.dyn_to_out_fp16[o] = [zero_u16; 12];
                }
            }
        }
    }
}

/// Preserves full-rank orthogonal `z_stage[0..16]` (`16` disjoint `(cell, lane)` stage coordinates)
/// and `z_head[0..8]` (`8` mutually orthogonal `W_ro_head` rows via modified Gram–Schmidt + minimum
/// row-norm floor) on `Strip 0` (`t = 0`) so upper-tier strips `s >= 1` inherit a non-degenerate
/// `24`-D latent modulation basis when `Arena 0` is locked (`ADR-0030`,
/// `ref[train.pipeline.control-projection-fit]`).
pub fn preserve_full_rank_strip0_latent_basis(strip: &mut SonaV5StripF64) {
    // 1. Ensure each of the 16 `z_stage[4*c + l]` channels maintains non-zero sensitivity on its
    //    disjoint `(c, l)` coordinate (`rank == 16`, diagonal Gram matrix).
    const MIN_Z_STAGE_COL_NORM_SQ: f64 = 1.0e-4;
    for c in 0..SONA_V5_CELLS_PER_STRIP {
        for l in 0..4 {
            let mut norm_sq = strip.z_stage_l_g[c][l].powi(2)
                + strip.z_stage_l_k[c][l].powi(2)
                + strip.z_stage_s_drive[c][l].powi(2)
                + strip.z_stage_d_bias[c][l].powi(2);
            if c == 3 {
                for st in 4..SONA_V5_STAGES_L {
                    norm_sq += strip.z_stage_l_g[st][l].powi(2) + strip.z_stage_l_k[st][l].powi(2);
                }
            }
            if !norm_sq.is_finite() || norm_sq < MIN_Z_STAGE_COL_NORM_SQ {
                strip.z_stage_l_g[c][l] = 0.5;
                strip.z_stage_l_k[c][l] = 0.25;
                strip.z_stage_s_drive[c][l] = 0.5;
                strip.z_stage_d_bias[c][l] = 0.125;
                if c == 3 {
                    for st in 4..SONA_V5_STAGES_L {
                        strip.z_stage_l_g[st][l] = 0.5;
                        strip.z_stage_l_k[st][l] = 0.25;
                    }
                }
            }
        }
    }

    // 2. Modified Gram-Schmidt orthogonalization across the 8 `56`-D `[L(28), R(28)]` `W_ro_head`
    //    rows, re-seeding any collapsed row onto its canonical disjoint feature block while keeping
    //    original row norms when already non-degenerate (`rank == 8`).
    const HEAD_VEC_LEN: usize = 2 * SONA_V5_FEATURES_PER_STRIP;
    const MIN_HEAD_NORM: f64 = 1.0e-2;
    let max_base_ro = strip
        .w_ro_lr
        .iter()
        .flatten()
        .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let fallback_seed = if max_base_ro > 1.0e-6 {
        (1.5 * max_base_ro).clamp(MIN_HEAD_NORM, 0.25)
    } else {
        0.25
    };

    let mut ortho_unit = [[0.0_f64; HEAD_VEC_LEN]; GRA_Z_HEAD_DIM];
    for k in 0..GRA_Z_HEAD_DIM {
        let mut row = [0.0_f64; HEAD_VEC_LEN];
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            row[f] = if strip.w_ro_head[k][0][f].is_finite() {
                strip.w_ro_head[k][0][f]
            } else {
                0.0
            };
            row[SONA_V5_FEATURES_PER_STRIP + f] = if strip.w_ro_head[k][1][f].is_finite() {
                strip.w_ro_head[k][1][f]
            } else {
                0.0
            };
        }
        let orig_norm = row.iter().map(|&v| v * v).sum::<f64>().sqrt();
        for prev_u in ortho_unit.iter().take(k) {
            let dot: f64 = row.iter().zip(prev_u.iter()).map(|(&a, &b)| a * b).sum();
            for (rv, &uv) in row.iter_mut().zip(prev_u.iter()) {
                *rv -= dot * uv;
            }
        }
        let mut norm = row.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if norm < MIN_HEAD_NORM {
            // Re-seed onto canonical disjoint block and re-orthogonalize against 0..k.
            row = [0.0; HEAD_VEC_LEN];
            let (f_start, f_len) = if k < 4 {
                (k * 4, 4)
            } else {
                (16 + (k - 4) * 3, 3)
            };
            for off in 0..f_len {
                let f = f_start + off;
                row[f] = fallback_seed;
                row[SONA_V5_FEATURES_PER_STRIP + f] = fallback_seed;
            }
            for prev_u in ortho_unit.iter().take(k) {
                let dot: f64 = row.iter().zip(prev_u.iter()).map(|(&a, &b)| a * b).sum();
                for (rv, &uv) in row.iter_mut().zip(prev_u.iter()) {
                    *rv -= dot * uv;
                }
            }
            norm = row.iter().map(|&v| v * v).sum::<f64>().sqrt();
            if norm < 1.0e-9 {
                // Guaranteed basis fallback along coordinate `e_e` orthogonal to `0..k`.
                for e in 0..HEAD_VEC_LEN {
                    let mut cand = [0.0_f64; HEAD_VEC_LEN];
                    cand[e] = fallback_seed;
                    for prev_u in ortho_unit.iter().take(k) {
                        let dot = cand[e] * prev_u[e];
                        for (cv, &uv) in cand.iter_mut().zip(prev_u.iter()) {
                            *cv -= dot * uv;
                        }
                    }
                    let cn = cand.iter().map(|&v| v * v).sum::<f64>().sqrt();
                    if cn > norm {
                        row = cand;
                        norm = cn;
                    }
                }
            }
        }
        let target_norm = orig_norm.clamp(MIN_HEAD_NORM, 16.0);
        let inv = if norm > 0.0 { 1.0 / norm } else { 0.0 };
        for i in 0..HEAD_VEC_LEN {
            ortho_unit[k][i] = row[i] * inv;
        }
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            strip.w_ro_head[k][0][f] = (ortho_unit[k][f] * target_norm).clamp(-16.0, 16.0);
            strip.w_ro_head[k][1][f] =
                (ortho_unit[k][SONA_V5_FEATURES_PER_STRIP + f] * target_norm).clamp(-16.0, 16.0);
        }
    }

    let _ = GRA_OFF_Z_STAGE;
    let _ = GRA_OFF_Z_HEAD;
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::bin::ControlClampDescriptorWire;
    use dnam_vm::control::descriptor::compute_scale_offset_norm;
    use zerocopy::byteorder::little_endian::F32;
    use zerocopy::{FromZeros, IntoBytes};

    use crate::runner::parallel::ParallelRunnerConfig;
    use crate::solver::gra::anchor::GraControlStem;
    use crate::solver::gra::trainer::{GraTrainConfig, train_gra_hypernetwork_end_to_end};
    use crate::solver::model::SonaV5ModelF64;

    use super::*;

    fn make_range_desc(min: f32, max: f32, def: f32) -> ControlClampDescriptorWire {
        let (scale, offset) = compute_scale_offset_norm(min, max);
        let mut w = ControlClampDescriptorWire::new_zeroed();
        w.ctrl_kind = 0;
        w.lobatto_degree = 3;
        w.default_val = F32::new(def);
        w.safe_min_base = F32::new(min);
        w.safe_max_base = F32::new(max);
        w.scale_norm = F32::new(scale);
        w.offset_norm = F32::new(offset);
        w.anchor_nodes_norm = [F32::new(0.0), F32::new(-1.0), F32::new(1.0)];
        w
    }

    #[test]
    fn test_row_partition_masks_preserve_t0_orthogonality_and_0ulp_tier_exclusive_rows() {
        assert_eq!(
            GraRowPartitionMask::for_tier(Tier::Lite).unlocked_row_count(),
            62
        );
        assert_eq!(
            GraRowPartitionMask::for_tier(Tier::Full).unlocked_row_count(),
            5
        );
        assert_eq!(
            GraRowPartitionMask::for_tier(Tier::Pro).unlocked_row_count(),
            6
        );
        assert_eq!(
            GraRowPartitionMask::for_tier(Tier::Ultra).unlocked_row_count(),
            8
        );

        // Collinear/collapsed W_ro_head rows are restored to 8 mutually orthogonal full-rank rows.
        let mut s0 = SonaV5StripF64::identity();
        for k in 0..8 {
            s0.w_ro_head[k][0][0] = 0.2;
            s0.w_ro_head[k][1][0] = 0.2;
        }
        s0.z_stage_l_g = [[0.0; 4]; 6];
        s0.z_stage_l_k = [[0.0; 4]; 6];
        s0.z_stage_s_drive = [[0.0; 4]; 4];
        s0.z_stage_d_bias = [[0.0; 4]; 4];
        preserve_full_rank_strip0_latent_basis(&mut s0);
        for j in 0..8 {
            let nj: f64 = s0.w_ro_head[j]
                .iter()
                .flatten()
                .map(|&v| v * v)
                .sum::<f64>()
                .sqrt();
            assert!(nj >= 1.0e-2);
            for k in (j + 1)..8 {
                let dot: f64 = s0.w_ro_head[j]
                    .iter()
                    .flatten()
                    .zip(s0.w_ro_head[k].iter().flatten())
                    .map(|(&a, &b)| a * b)
                    .sum();
                assert!(
                    dot.abs() < 1.0e-12,
                    "heads {j} and {k} not orthogonal: {dot:.3e}"
                );
            }
        }

        // End-to-end t=0 -> t=1 row-partitioned GRA fit: Full updates ONLY g_strip[1] & op_t_q[4..8]
        // while keeping trunk, Strip 0 modulation weights, and all Lite rows 0-ULP invariant & BIBO-safe!
        let sr = 48_000.0;
        let n = 512;
        let dry: Vec<f64> = (0..n)
            .map(|i| 0.35 * (TAU * 240.0 * (i as f64) / sr).sin())
            .collect();
        let t_star: Vec<f64> = dry.iter().map(|&x| (1.4 * x).tanh() * 0.6).collect();
        let t_hi: Vec<f64> = dry.iter().map(|&x| (2.3 * x).tanh() * 0.85).collect();
        let u_star = [0.5_f64];
        let u_hi = [0.95_f64];
        let stems = [
            GraControlStem {
                stem_id: "star",
                is_star_center: true,
                is_sweep: false,
                dry_l: &dry,
                dry_r: &dry,
                target_l: &t_star,
                target_r: &t_star,
                phys_controls: &u_star,
                sweep_phys_ticks: None,
                stem_weight: 1.0,
            },
            GraControlStem {
                stem_id: "hi",
                is_star_center: false,
                is_sweep: false,
                dry_l: &dry,
                dry_r: &dry,
                target_l: &t_hi,
                target_r: &t_hi,
                phys_controls: &u_hi,
                sweep_phys_ticks: None,
                stem_weight: 1.0,
            },
        ];

        let mut model = SonaV5ModelF64::new(sr);
        model.oversample_factor = 1;
        model.controls = vec![make_range_desc(0.0, 1.0, 0.5)];
        model.strips[0].w_in_mid = [0.6, 0.4, 0.3, 0.2];
        model.strips[0].stages_s[0].drive = [1.4; 4];
        model.strips[0].w_ro_lr[0][16] = 0.5;
        model.strips[0].w_ro_lr[1][16] = 0.5;
        model.strips[1].w_in_mid = [0.4, 0.3, 0.2, 0.1];
        model.strips[1].stages_s[0].drive = [1.8; 4];
        model.strips[1].w_ro_lr[0][16] = 0.3;
        model.strips[1].w_ro_lr[1][16] = 0.3;

        let lite_res = train_gra_hypernetwork_end_to_end(
            &mut model,
            &stems,
            &GraTrainConfig {
                tier: Tier::Lite,
                sample_rate_hz: sr,
                oversample_factor: 1,
                is_stereo: false,
                steps: 4,
                lr: 3.0e-2,
                row_mask: Some(GraRowPartitionMask::for_tier(Tier::Lite)),
                parallel: ParallelRunnerConfig::with_threads(1),
                ..GraTrainConfig::default()
            },
        )
        .unwrap();
        assert!(lite_res.bibo_report.vm_audit_safe);
        let lite_wire = lite_res.control_bus_wire;
        let strip0_locked = model.strips[0];
        for r in (GRA_OFF_G_STRIP + 1)..(GRA_OFF_G_STRIP + 8) {
            assert_eq!(lite_wire.w_rat_direct_fp16[r].as_bytes(), &[0_u8; 32]);
        }
        for r in (GRA_OFF_OP_T_Q + 4)..(GRA_OFF_OP_T_Q + 16) {
            assert_eq!(lite_wire.w_rat_direct_fp16[r].as_bytes(), &[0_u8; 32]);
        }

        let full_mask = GraRowPartitionMask::for_tier(Tier::Full);
        let full_res = train_gra_hypernetwork_end_to_end(
            &mut model,
            &stems,
            &GraTrainConfig {
                tier: Tier::Full,
                sample_rate_hz: sr,
                oversample_factor: 1,
                is_stereo: false,
                steps: 5,
                lr: 4.0e-2,
                row_mask: Some(full_mask),
                parallel: ParallelRunnerConfig::with_threads(1),
                ..GraTrainConfig::default()
            },
        )
        .unwrap();
        assert!(full_res.bibo_report.vm_audit_safe);
        assert_eq!(
            model.strips[0], strip0_locked,
            "Strip 0 must remain 0-ULP locked at Full"
        );
        let full_wire = full_res.control_bus_wire;
        assert_eq!(
            full_wire.w_in_fp16.as_bytes(),
            lite_wire.w_in_fp16.as_bytes()
        );
        assert_eq!(
            full_wire.w_num_fp16.as_bytes(),
            lite_wire.w_num_fp16.as_bytes()
        );
        for o in 0..GRA_OUT_DELTA_DIM {
            if !full_mask.active_rows[o] {
                assert_eq!(
                    full_wire.w_rat_direct_fp16[o].as_bytes(),
                    lite_wire.w_rat_direct_fp16[o].as_bytes(),
                    "frozen row {o} changed during Full row-masked fit"
                );
            }
        }
    }
}
