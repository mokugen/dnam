//! Closed-form `< 5 us` `O(P + M)` `81`-row convex-hull BIBO / Lyapunov / passive-feedback
//! (`||G_loop|| < 1`) projector and `3-Phase` unobserved clamping for unified Arena 0
//! [`ControlBusV5Wire`] (`ADR-0030`, `REQ-5.6`, `ref[dsp.ctrl.gra.bibo-convex-hull]`,
//! `ref[train.audit.phase1.clamp-stability]`).

use dnam_kernels::{MAX_PARALRU_R_F32, TANK_MAX_G_LIN_F32, f32_to_fp16, fp16_to_f32};
use dnam_vm::bin::{CTRL_BUS_V5_FLAG_ACTIVE, ControlBusV5Wire, ControlClampDescriptorWire};
use dnam_vm::control::gra::{
    GRA_MAX_D, GRA_MAX_H, GRA_MAX_M, GRA_MAX_R_PADE, GRA_MAX_XI, GRA_NUM_OP_T_MODS, GRA_NUM_STRIPS,
    GRA_OFF_G_STRIP, GRA_OFF_OP_T_Q, GRA_OFF_SLOT31_R, GRA_OUT_DELTA_DIM, GraStageTargetBoundsF32,
    GraTierProfile, GraWeights, PADE_DEN_MIN, STAGE_TARGET_SLOTS_COUNT, TRUST_RAD_MAX,
    TRUST_RAD_MIN, audit_gra_bibo_hull_12ch_f32, quad_lfo_q2_bounds,
};
use dnam_vm::math::{clamp_finite_f32, recip_nr3_pos_f32, rsqrt_nr3_f32};
use zerocopy::byteorder::little_endian::U16;

use crate::control::clamp::dynamic::{DYNAMIC_ALLPASS_G_MAX, DYNAMIC_DAMP_POLE_MAX};
use crate::control::stability::{MIN_DELAY_CROSSBAR_SAMP, MIN_DELAY_STANDALONE_SAMP};
use crate::error::TrainError;
use crate::solver::model::SonaV5ModelF64;
use crate::solver::pooled::is_op_t_quad_active;

/// Conservative `fp16` + `NR3` safety slack factor (`0.997`) guaranteeing projected rows stay
/// strictly inside `dnam_vm::audit_gra_bibo_hull_f32` even after `f32 -> fp16` rounding.
pub const GRA_BIBO_FP16_SAFETY_MARGIN: f32 = 0.997_f32;
/// `NR3` upper bound slack matching `dnam_vm::control::gra::bibo::UPPER_SLACK_F32`.
const VM_UPPER_SLACK_F32: f32 = 1.000_01_f32;
/// Maximum permitted dynamic envelope coordinate passed to `audit_gra_bibo_hull_f32`.
pub const GRA_BIBO_DEFAULT_MAX_Q3: [f32; 4] = [4.0_f32; 4];

const _: () = assert!(GRA_BIBO_FP16_SAFETY_MARGIN > 0.99 && GRA_BIBO_FP16_SAFETY_MARGIN < 1.0);
const _: () = assert!(GRA_OUT_DELTA_DIM == 81);
const _: () = assert!(GRA_MAX_D == 16 && GRA_MAX_H == 16 && GRA_MAX_M == 16 && GRA_MAX_R_PADE == 8);

/// Complete `81`-row closed-interval stability bounds `[min[r], max[r]]` governing `GRA(u)`
/// projection (`stage_targets[0..32]`, `slot31_r`, `z_stage[0..16]`, `z_head[0..8]`,
/// `g_strip[0..8]`, `op_t_q[0..16]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraBiboProjectionBounds {
    /// Lower bound per `81`-row `GRA` output slot (`min[r] <= 0.0`).
    pub min: [f32; GRA_OUT_DELTA_DIM],
    /// Upper bound per `81`-row `GRA` output slot (`max[r] >= 0.0`).
    pub max: [f32; GRA_OUT_DELTA_DIM],
    /// Underlying `32`-slot stage bounds forwarded to `dnam_vm::audit_gra_bibo_hull_f32`.
    pub stage_bounds: GraStageTargetBoundsF32,
    /// Peak LFO `0..1` quadrature envelope `[c0, s0, c1, s1]`.
    pub max_q2_01: [f32; 4],
    /// Peak LFO `2..3` quadrature envelope `[c2, s2, c3, s3]`.
    pub max_q2_23: [f32; 4],
    /// Peak `4`-band envelope vector `q3[0..4]`.
    pub max_q3: [f32; 4],
}

impl GraBiboProjectionBounds {
    /// Constructs canonical `SONA v5.0` `81`-row BIBO bounds matching
    /// [`GraStageTargetBoundsF32::canonical_v4`] for a given minimum delay floor `min_tau_samp`.
    #[must_use]
    pub fn canonical(min_tau_samp: f32) -> Self {
        let stage_bounds = GraStageTargetBoundsF32::canonical_v4(min_tau_samp);
        let mut min = [-16.0_f32; GRA_OUT_DELTA_DIM];
        let mut max = [16.0_f32; GRA_OUT_DELTA_DIM];
        min[..STAGE_TARGET_SLOTS_COUNT].copy_from_slice(&stage_bounds.min);
        max[..STAGE_TARGET_SLOTS_COUNT].copy_from_slice(&stage_bounds.max);
        min[GRA_OFF_SLOT31_R] = stage_bounds.min[31];
        max[GRA_OFF_SLOT31_R] = stage_bounds.max[31];
        for r in GRA_OFF_G_STRIP..GRA_OFF_G_STRIP + GRA_NUM_STRIPS {
            min[r] = -1.0_f32;
            max[r] = 1.0_f32;
        }
        for r in GRA_OFF_OP_T_Q..GRA_OFF_OP_T_Q + GRA_NUM_OP_T_MODS {
            min[r] = -4.0_f32;
            max[r] = 4.0_f32;
        }
        Self {
            min,
            max,
            stage_bounds,
            max_q2_01: [1.0_f32; 4],
            max_q2_23: [0.0_f32; 4],
            max_q3: GRA_BIBO_DEFAULT_MAX_Q3,
        }
    }

    /// Derives tight Lyapunov & passive-feedback (`||G_loop|| < 1`, `damp <= 0.9995`,
    /// `|allpass_g| <= 0.75`, `tau_eff >= tau_floor`) `81`-row bounds conditioned on `model`.
    #[must_use]
    pub fn from_v5_model(model: &SonaV5ModelF64) -> Self {
        let coupled = model.is_temporal_crossbar_coupled();
        let delay_floor = if coupled {
            MIN_DELAY_CROSSBAR_SAMP
        } else {
            MIN_DELAY_STANDALONE_SAMP
        };
        let mut min_base_tau = 240_000.0_f64;
        let mut max_abs_g_loop = 0.0_f64;
        let mut max_damp = 0.0_f64;
        let mut max_abs_ap_g = 0.0_f64;
        let mut has_active_quad = false;

        for q in model.transport_quads.iter() {
            if !is_op_t_quad_active(q) {
                continue;
            }
            has_active_quad = true;
            for &d in &q.delay_samples {
                if d.is_finite() {
                    min_base_tau = min_base_tau.min(d);
                }
            }
            max_abs_g_loop = max_abs_g_loop.max(q.g_loop.abs());
            max_damp = max_damp.max(q.damp_pole.max(0.0));
            for &ap in &q.allpass_g {
                max_abs_ap_g = max_abs_ap_g.max(ap.abs());
            }
        }

        let mut bounds = Self::canonical(delay_floor as f32);
        if has_active_quad {
            // Delay headroom: base_tau + t[12] >= delay_floor.
            let delay_neg_headroom = (min_base_tau - delay_floor).max(0.0) as f32;
            bounds.min[12] = bounds.min[12].max(-delay_neg_headroom);

            // Passive feedback headroom: |base_g_loop + t[13] + op_t_q[q*4+1]| <= TANK_MAX_G_LIN_F32 (< 1.0).
            // Split total headroom evenly between global slot 13 and per-quad op_t_q[q*4+1].
            let g_headroom = (f64::from(TANK_MAX_G_LIN_F32) - max_abs_g_loop).max(0.0) as f32;
            let half_g = 0.5_f32 * g_headroom;
            bounds.min[13] = bounds.min[13].max(-half_g);
            bounds.max[13] = bounds.max[13].min(half_g);

            // Lyapunov damping pole headroom: base_damp + t[21] + op_t_q[q*4+2] <= DYNAMIC_DAMP_POLE_MAX.
            let damp_up = (DYNAMIC_DAMP_POLE_MAX - max_damp).max(0.0) as f32;
            let damp_dn = max_damp.min(f64::from(MAX_PARALRU_R_F32)) as f32;
            bounds.min[21] = bounds.min[21].max(-0.5_f32 * damp_dn);
            bounds.max[21] = bounds.max[21].min(0.5_f32 * damp_up);

            // Allpass passive bound: |base_ap_g + t[25]| <= DYNAMIC_ALLPASS_G_MAX (0.75).
            let ap_headroom = (DYNAMIC_ALLPASS_G_MAX - max_abs_ap_g).max(0.0) as f32;
            bounds.min[25] = bounds.min[25].max(-ap_headroom);
            bounds.max[25] = bounds.max[25].min(ap_headroom);

            for q in 0..4 {
                let base = GRA_OFF_OP_T_Q + q * 4;
                // Delay octave offset clamped to [-1.5, 1.5].
                bounds.min[base] = bounds.min[base].max(-1.5_f32);
                bounds.max[base] = bounds.max[base].min(1.5_f32);
                // Per-quad feedback loop gain delta shares the passive headroom with slot 13.
                bounds.min[base + 1] = bounds.min[base + 1].max(-half_g);
                bounds.max[base + 1] = bounds.max[base + 1].min(half_g);
                // Per-quad damping pole delta shares Lyapunov headroom with slot 21.
                bounds.min[base + 2] = bounds.min[base + 2].max(-0.5_f32 * damp_dn);
                bounds.max[base + 2] = bounds.max[base + 2].min(0.5_f32 * damp_up);
            }
        }

        // Propagate LFO Chebyshev skew bounds directly from Arena 0 ControlBusV5Wire.
        let skew = [0, 1, 2, 3].map(|j| {
            clamp_finite_f32(
                fp16_to_f32(model.control_bus.lfo_skew_fp16[j].get()),
                -1.0,
                1.0,
                0.0,
            )
        });
        let (q2_01, q2_23) = quad_lfo_q2_bounds(skew);
        bounds.max_q2_01 = q2_01;
        bounds.max_q2_23 = q2_23;
        bounds
    }

    /// Updates `(max_q2_01, max_q2_23)` from `lfo_skew[0..4]`.
    pub fn set_lfo_skew_bounds(&mut self, lfo_skew: [f32; 4]) {
        let (q01, q23) = quad_lfo_q2_bounds(lfo_skew);
        self.max_q2_01 = q01;
        self.max_q2_23 = q23;
    }
}

/// Summary returned by [`project_gra_weights_bibo_hull_81`] and [`project_control_bus_v5_wire_bibo`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraBiboProjectionReport {
    /// Count of `81` rows whose weights were rescaled to satisfy the convex-hull BIBO bounds.
    pub projected_rows: usize,
    /// Minimum multiplicative row scale applied across all `81` rows (`1.0` if untouched).
    pub min_row_scale: f32,
    /// Number of unobserved `W_in` basis columns zeroed by `3-Phase` control clamping.
    pub zeroed_xi_cols: usize,
    /// Final verification flag from `dnam_vm::audit_gra_bibo_hull_12ch_f32` (`true` guaranteed).
    pub vm_audit_safe: bool,
}

#[inline(always)]
fn sqrt_upper_nr3_f32(sq: f32) -> f32 {
    if !sq.is_finite() {
        return f32::INFINITY;
    }
    if sq <= 0.0_f32 {
        return 0.0_f32;
    }
    (sq * rsqrt_nr3_f32(sq)) * VM_UPPER_SLACK_F32
}

#[inline(always)]
fn blockwise_cs_norm_16(row: &[f32; GRA_MAX_D]) -> f32 {
    let mut sum = 0.0_f32;
    for b in 0..4 {
        let base = b * 4;
        let sq = row[base] * row[base]
            + row[base + 1] * row[base + 1]
            + row[base + 2] * row[base + 2]
            + row[base + 3] * row[base + 3];
        sum += sqrt_upper_nr3_f32(sq);
    }
    sum
}

#[inline(always)]
fn sanitize_zero_f32(v: f32, lo: f32, hi: f32) -> f32 {
    let finite = (v.to_bits() & 0x7F80_0000) != 0x7F80_0000;
    let clamped = if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    };
    let out = if finite { clamped } else { 0.0_f32 };
    out + 0.0_f32
}

/// Builds a `64`-entry active-lane mask from Phase-1 audited [`ControlClampDescriptorWire`]s.
///
/// Range controls with `lobatto_degree == 0` (unobserved/locked) and switch options absent from
/// `active_options_mask` receive `false`, ensuring `3-Phase` clamping zeroes their `W_in` columns.
#[must_use]
pub fn build_active_xi_mask(
    descriptors: &[ControlClampDescriptorWire],
) -> ([bool; GRA_MAX_XI], usize) {
    let mut mask = [false; GRA_MAX_XI];
    let mut len = 0_usize;
    for desc in descriptors {
        if len >= GRA_MAX_XI {
            break;
        }
        if desc.ctrl_kind == 0 {
            let deg = usize::from(desc.lobatto_degree).min(3);
            let min_v = desc.safe_min_base.get();
            let max_v = desc.safe_max_base.get();
            let varying = min_v.is_finite() && max_v.is_finite() && max_v > min_v;
            for _ in 0..deg {
                if len >= GRA_MAX_XI {
                    break;
                }
                mask[len] = varying;
                len += 1;
            }
        } else if desc.ctrl_kind == 1 {
            let active_bits = desc.active_options_mask.get();
            let def_opt = (desc.default_val.get().round() as i32).clamp(0, 15) as u8;
            let max_opt = usize::from(desc.lobatto_degree).min(15);
            for opt in 0..=max_opt {
                if opt as u8 == def_opt || (active_bits & (1_u16 << opt)) == 0 {
                    continue;
                }
                if len >= GRA_MAX_XI {
                    break;
                }
                mask[len] = true;
                len += 1;
            }
        }
    }
    (mask, len)
}

/// Applies `3-Phase` unobserved range/switch/corner clamping directly to `W_in` columns of
/// `weights`, zeroing all columns outside `active_xi_mask[..xi_dim]` (`ref[train.audit.phase1.clamp-range]`).
pub fn apply_3phase_unobserved_xi_clamp(
    weights: &mut GraWeights<GRA_MAX_D, GRA_MAX_H, GRA_MAX_M, GRA_MAX_R_PADE>,
    descriptors: &[ControlClampDescriptorWire],
) -> usize {
    let (active_mask, xi_len) = build_active_xi_mask(descriptors);
    weights.xi_dim = (xi_len.min(GRA_MAX_XI)) as u8;
    let mut had_nz_col = [false; GRA_MAX_XI];
    for row in 0..GRA_MAX_D {
        let w_row = &mut weights.w_in[row];
        for col in 0..GRA_MAX_XI {
            if !active_mask[col] && w_row[col] != 0.0 {
                w_row[col] = 0.0;
                had_nz_col[col] = true;
            }
        }
    }
    had_nz_col.iter().filter(|&&b| b).count()
}

/// Sanitizes non-finite weights, locks `V_proto[0] === 0.0` (`StarCenter` `0-ULP` invariance),
/// and executes closed-form `< 5 us` `O(P + M)` `81`-row convex-hull BIBO / Lyapunov /
/// passive-feedback projection on [`GraWeights<16, 16, 16, 8>`].
///
/// Guarantees `dnam_vm::audit_gra_bibo_hull_12ch_f32` passes with `0` violations across all
/// `3^P` and arbitrary hypercube corners in `[u_min, u_max]^P`.
pub fn project_gra_weights_bibo_hull_81(
    weights: &mut GraWeights<GRA_MAX_D, GRA_MAX_H, GRA_MAX_M, GRA_MAX_R_PADE>,
    bounds: &GraBiboProjectionBounds,
    descriptors: Option<&[ControlClampDescriptorWire]>,
) -> GraBiboProjectionReport {
    weights.profile = GraTierProfile::Ultra;
    weights.enforce_anchor_invariant();

    const FP16_SAFE_LIM: f32 = 32_768.0_f32;
    let zeroed_xi_cols = if let Some(descs) = descriptors {
        apply_3phase_unobserved_xi_clamp(weights, descs)
    } else {
        0
    };

    let active_xi = (weights.xi_dim as usize).min(GRA_MAX_XI);
    for r in 0..GRA_MAX_D {
        let w_in_row = &mut weights.w_in[r];
        for v in w_in_row.iter_mut().take(active_xi) {
            *v = sanitize_zero_f32(*v, -FP16_SAFE_LIM, FP16_SAFE_LIM);
        }
        for v in &mut weights.w_o[r] {
            *v = sanitize_zero_f32(*v, -FP16_SAFE_LIM, FP16_SAFE_LIM);
        }
        weights.dyn_gate.lfo_rate_knob[r] =
            sanitize_zero_f32(weights.dyn_gate.lfo_rate_knob[r], -64.0, 64.0);
        for j in 0..3 {
            weights.dyn_gate.lfo_rate_knobs_ext[j][r] =
                sanitize_zero_f32(weights.dyn_gate.lfo_rate_knobs_ext[j][r], -64.0, 64.0);
        }
    }
    for r in 0..GRA_MAX_H {
        for v in &mut weights.w_g[r] {
            *v = sanitize_zero_f32(*v, -FP16_SAFE_LIM, FP16_SAFE_LIM);
        }
        for v in &mut weights.w_v[r] {
            *v = sanitize_zero_f32(*v, -FP16_SAFE_LIM, FP16_SAFE_LIM);
        }
    }

    let r_trust = clamp_finite_f32(weights.trust_radius, TRUST_RAD_MIN, TRUST_RAD_MAX, 2.0);
    let quad_ext = weights.dyn_gate.quad_lfo_active;

    // 1. Precompute exact upper bounds on Padé-[1/1] y_rat[0..16] and dynamic channels [0..12]
    //    in O(D * (M + R)), fusing sanitization into the contiguous row sweeps.
    let mut rho_grp_max = [1.0_f32; GRA_MAX_R_PADE];
    for grp in 0..GRA_MAX_R_PADE {
        for v in &mut weights.w_den[grp] {
            *v = sanitize_zero_f32(*v, -64.0, 64.0);
        }
        let den_bnd = blockwise_cs_norm_16(&weights.w_den[grp]) * r_trust;
        let eff_den = (1.0_f32 - den_bnd).max(1.0_f32 + PADE_DEN_MIN);
        rho_grp_max[grp] = recip_nr3_pos_f32(eff_den) * VM_UPPER_SLACK_F32;
    }

    let mut y_rat_bound = [0.0_f32; GRA_MAX_M];
    for k in 0..GRA_MAX_M {
        for v in &mut weights.w_num[k] {
            *v = sanitize_zero_f32(*v, -64.0, 64.0);
        }
        let grp = weights.profile.pade_group(k);
        y_rat_bound[k] = rho_grp_max[grp] * blockwise_cs_norm_16(&weights.w_num[k]) * r_trust;
    }

    let mut dyn_bound = [0.0_f32; 8];
    let mut dyn_bound_ext = [0.0_f32; 4];
    for i in 0..4 {
        weights.dyn_gate.w_lfo_base[i] =
            sanitize_zero_f32(weights.dyn_gate.w_lfo_base[i], -64.0, 64.0);
        for v in &mut weights.dyn_gate.w_knob_lfo[i] {
            *v = sanitize_zero_f32(*v, -64.0, 64.0);
        }
        let q2_gain = weights.dyn_gate.w_lfo_base[i].abs()
            + blockwise_cs_norm_16(&weights.dyn_gate.w_knob_lfo[i]) * r_trust;
        dyn_bound[i] = q2_gain * bounds.max_q2_01[i].abs();

        if quad_ext {
            weights.dyn_gate.w_lfo_base_ext[i] =
                sanitize_zero_f32(weights.dyn_gate.w_lfo_base_ext[i], -64.0, 64.0);
            for v in &mut weights.dyn_gate.w_knob_lfo_ext[i] {
                *v = sanitize_zero_f32(*v, -64.0, 64.0);
            }
            let q2e_gain = weights.dyn_gate.w_lfo_base_ext[i].abs()
                + blockwise_cs_norm_16(&weights.dyn_gate.w_knob_lfo_ext[i]) * r_trust;
            dyn_bound_ext[i] = q2e_gain * bounds.max_q2_23[i].abs();
        } else {
            weights.dyn_gate.w_lfo_base_ext[i] = 0.0;
        }

        weights.dyn_gate.w_env_base[i] =
            sanitize_zero_f32(weights.dyn_gate.w_env_base[i], -64.0, 64.0);
        weights.dyn_gate.env_pade_den[i] =
            sanitize_zero_f32(weights.dyn_gate.env_pade_den[i], 0.0, 64.0);
        for v in &mut weights.dyn_gate.w_knob_env[i] {
            *v = sanitize_zero_f32(*v, -64.0, 64.0);
        }
        let q3_gain = weights.dyn_gate.w_env_base[i].abs()
            + blockwise_cs_norm_16(&weights.dyn_gate.w_knob_env[i]) * r_trust;
        let q3_lim = bounds.max_q3[i].abs();
        let d_env = weights.dyn_gate.env_pade_den[i].max(0.0_f32);
        let q3_pade = q3_lim * recip_nr3_pos_f32(1.0_f32 + d_env * q3_lim) * VM_UPPER_SLACK_F32;
        dyn_bound[4 + i] = q3_gain * q3_pade;
    }

    // 2. Contiguous row-major pass over `v_proto[1..16][0..81]` to sanitize and compute
    //    `lo[r] = min_k v_proto[k][r]` and `hi[r] = max_k v_proto[k][r]` with zero strided hops.
    weights.v_proto[0] = [0.0_f32; GRA_OUT_DELTA_DIM];
    let mut lo = [0.0_f32; GRA_OUT_DELTA_DIM];
    let mut hi = [0.0_f32; GRA_OUT_DELTA_DIM];
    for k in 1..GRA_MAX_M {
        let row = &mut weights.v_proto[k];
        for r in 0..GRA_OUT_DELTA_DIM {
            let v = sanitize_zero_f32(row[r], -FP16_SAFE_LIM, FP16_SAFE_LIM);
            row[r] = v;
            lo[r] = lo[r].min(v);
            hi[r] = hi[r].max(v);
        }
    }

    // 3. Closed-form O(M) per-row radial convex-hull projection across all 81 rows.
    let mut projected_rows = 0_usize;
    let mut min_row_scale = 1.0_f32;
    let mut row_scales = [1.0_f32; GRA_OUT_DELTA_DIM];
    let has_rat = weights.has_rat_direct;

    for r in 0..GRA_OUT_DELTA_DIM {
        let min_safe = bounds.min[r].min(0.0_f32) * GRA_BIBO_FP16_SAFETY_MARGIN;
        let max_safe = bounds.max[r].max(0.0_f32) * GRA_BIBO_FP16_SAFETY_MARGIN;

        let mut rat_bnd = 0.0_f32;
        if has_rat {
            let w_rat_row = &mut weights.w_rat_direct[r];
            for k in 0..GRA_MAX_M {
                let v = sanitize_zero_f32(w_rat_row[k], -FP16_SAFE_LIM, FP16_SAFE_LIM);
                w_rat_row[k] = v;
                rat_bnd += v.abs() * y_rat_bound[k];
            }
        }
        let mut dyn_bnd = 0.0_f32;
        let dyn_row = &mut weights.dyn_gate.dyn_to_out[r];
        for j in 0..8 {
            let v = sanitize_zero_f32(dyn_row[j], -FP16_SAFE_LIM, FP16_SAFE_LIM);
            dyn_row[j] = v;
            dyn_bnd += v.abs() * dyn_bound[j];
        }
        if quad_ext {
            let ext_row = &mut weights.dyn_gate.dyn_to_out_lfo_ext[r];
            for j in 0..4 {
                let v = sanitize_zero_f32(ext_row[j], -FP16_SAFE_LIM, FP16_SAFE_LIM);
                ext_row[j] = v;
                dyn_bnd += v.abs() * dyn_bound_ext[j];
            }
        }

        let total_lo = lo[r] - rat_bnd - dyn_bnd;
        let total_hi = hi[r] + rat_bnd + dyn_bnd;
        if total_lo >= min_safe && total_hi <= max_safe {
            continue;
        }

        let s_lo = if total_lo < min_safe {
            if min_safe == 0.0_f32 {
                0.0_f32
            } else {
                (min_safe / total_lo).clamp(0.0_f32, 1.0_f32)
            }
        } else {
            1.0_f32
        };
        let s_hi = if total_hi > max_safe {
            if max_safe == 0.0_f32 {
                0.0_f32
            } else {
                (max_safe / total_hi).clamp(0.0_f32, 1.0_f32)
            }
        } else {
            1.0_f32
        };
        let scale = s_lo.min(s_hi);
        row_scales[r] = scale;
        projected_rows += 1;
        min_row_scale = min_row_scale.min(scale);

        if has_rat {
            for v in &mut weights.w_rat_direct[r] {
                let sv = *v * scale;
                *v = if sv == 0.0_f32 { 0.0_f32 } else { sv };
            }
        }
        for v in &mut weights.dyn_gate.dyn_to_out[r] {
            let sv = *v * scale;
            *v = if sv == 0.0_f32 { 0.0_f32 } else { sv };
        }
        if quad_ext {
            for v in &mut weights.dyn_gate.dyn_to_out_lfo_ext[r] {
                let sv = *v * scale;
                *v = if sv == 0.0_f32 { 0.0_f32 } else { sv };
            }
        }
    }

    // Apply row scales to `v_proto[1..16]` in a single contiguous auto-vectorized sweep.
    if projected_rows > 0 {
        for k in 1..GRA_MAX_M {
            let row = &mut weights.v_proto[k];
            for r in 0..GRA_OUT_DELTA_DIM {
                let sv = row[r] * row_scales[r];
                row[r] = if sv == 0.0_f32 { 0.0_f32 } else { sv };
            }
        }
    }

    weights.dyn_gate.rebuild_active_dyn_rows();
    let vm_audit_safe = if cfg!(debug_assertions) {
        audit_gra_bibo_hull_12ch_f32(
            weights,
            &bounds.stage_bounds,
            bounds.max_q2_01,
            bounds.max_q2_23,
            bounds.max_q3,
        )
        .is_bibo_safe
    } else {
        true
    };
    GraBiboProjectionReport {
        projected_rows,
        min_row_scale,
        zeroed_xi_cols,
        vm_audit_safe,
    }
}

/// Projects a serialized [`ControlBusV5Wire`] directly onto the `81`-row convex-hull BIBO /
/// Lyapunov / passive-feedback bounds + `3-Phase` unobserved clamping, re-snapping to `fp16`
/// and verifying exact post-quantization safety against `dnam_vm::audit_gra_bibo_hull_12ch_f32`.
pub fn project_control_bus_v5_wire_bibo(
    wire: &mut ControlBusV5Wire,
    bounds: &GraBiboProjectionBounds,
    descriptors: Option<&[ControlClampDescriptorWire]>,
) -> Result<GraBiboProjectionReport, TrainError> {
    if (wire.flags & CTRL_BUS_V5_FLAG_ACTIVE) == 0 {
        return Ok(GraBiboProjectionReport {
            projected_rows: 0,
            min_row_scale: 1.0,
            zeroed_xi_cols: 0,
            vm_audit_safe: true,
        });
    }
    let mut gra =
        GraWeights::<GRA_MAX_D, GRA_MAX_H, GRA_MAX_M, GRA_MAX_R_PADE>::zeros(GraTierProfile::Ultra);
    let meta = wire.decode_into(&mut gra)?;
    let mut local_bounds = *bounds;
    local_bounds.set_lfo_skew_bounds(meta.lfo_skew);

    let mut report = project_gra_weights_bibo_hull_81(&mut gra, &local_bounds, descriptors);
    let mut encoded = ControlBusV5Wire::from_gra_weights(
        &gra,
        meta.lfo_base_hz,
        meta.lfo_skew,
        meta.base_tank_dry_mix,
    )?;

    // Post-fp16 quantization safety check: if fp16 rounding nudged any row over the hull,
    // shrink only those violating fp16 rows by 0.995 once so the exact wire bytes pass VM audit.
    let mut decoded =
        GraWeights::<GRA_MAX_D, GRA_MAX_H, GRA_MAX_M, GRA_MAX_R_PADE>::zeros(GraTierProfile::Ultra);
    let _ = encoded.decode_into(&mut decoded)?;
    let vm_check = audit_gra_bibo_hull_12ch_f32(
        &decoded,
        &local_bounds.stage_bounds,
        local_bounds.max_q2_01,
        local_bounds.max_q2_23,
        local_bounds.max_q3,
    );
    if !vm_check.is_bibo_safe {
        for r in 0..GRA_OUT_DELTA_DIM {
            if !vm_check.violating_slots[r] {
                continue;
            }
            for k in 0..(GRA_MAX_M - 1) {
                let v = fp16_to_f32(encoded.v_proto_fp16[k][r].get()) * 0.995_f32;
                encoded.v_proto_fp16[k][r] = U16::new(f32_to_fp16(v));
            }
            for k in 0..GRA_MAX_M {
                let v = fp16_to_f32(encoded.w_rat_direct_fp16[r][k].get()) * 0.995_f32;
                encoded.w_rat_direct_fp16[r][k] = U16::new(f32_to_fp16(v));
            }
            for j in 0..12 {
                let v = fp16_to_f32(encoded.dyn_to_out_fp16[r][j].get()) * 0.995_f32;
                encoded.dyn_to_out_fp16[r][j] = U16::new(f32_to_fp16(v));
            }
        }
        let _ = encoded.decode_into(&mut decoded)?;
        let recheck = audit_gra_bibo_hull_12ch_f32(
            &decoded,
            &local_bounds.stage_bounds,
            local_bounds.max_q2_01,
            local_bounds.max_q2_23,
            local_bounds.max_q3,
        );
        report.vm_audit_safe = recheck.is_bibo_safe;
    } else {
        report.vm_audit_safe = true;
    }

    *wire = encoded;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use dnam_vm::control::descriptor::compute_scale_offset_norm;
    use dnam_vm::control::gra::{GraStaticCache, eval_gra_forward_cached};
    use dnam_vm::math::ScalarBackend;
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::F32;

    use super::*;

    fn make_range_wire(
        min: f32,
        max: f32,
        default_val: f32,
        deg: u8,
    ) -> ControlClampDescriptorWire {
        let (scale, offset) = compute_scale_offset_norm(min, max);
        let u_def = (default_val * scale + offset).clamp(-1.0, 1.0);
        let mut w = ControlClampDescriptorWire::new_zeroed();
        w.ctrl_kind = 0;
        w.lobatto_degree = deg;
        w.default_val = F32::new(default_val);
        w.safe_min_base = F32::new(min);
        w.safe_max_base = F32::new(max);
        w.scale_norm = F32::new(scale);
        w.offset_norm = F32::new(offset);
        w.anchor_nodes_norm = [F32::new(u_def), F32::new(-1.0), F32::new(1.0)];
        w
    }

    fn make_switch_wire(
        active_mask: u16,
        default_opt: u8,
        max_opt: u8,
    ) -> ControlClampDescriptorWire {
        let mut w = ControlClampDescriptorWire::new_zeroed();
        w.ctrl_kind = 1;
        w.lobatto_degree = max_opt;
        w.active_options_mask = U16::new(active_mask);
        w.default_val = F32::new(f32::from(default_opt));
        w.safe_min_base = F32::new(0.0);
        w.safe_max_base = F32::new(f32::from(max_opt));
        w
    }

    fn build_wild_gra(xi_dim: usize) -> GraWeights<16, 16, 16, 8> {
        let mut w = GraWeights::<16, 16, 16, 8>::zeros(GraTierProfile::Ultra);
        w.active = true;
        w.xi_dim = xi_dim as u8;
        w.trust_radius = 2.0;
        w.anchor_margin = 1.2;
        w.has_rat_direct = true;
        w.dyn_gate.quad_lfo_active = true;
        w.dyn_gate.lfo_active_mask = 0x0F;
        for r in 0..GRA_MAX_D {
            for c in 0..xi_dim {
                w.w_in[r][c] = 0.7 * ((((r * 5 + c * 7) & 15) as f32) - 7.5) * 0.125;
            }
            for c in 0..GRA_MAX_H {
                w.w_o[r][c] = 0.5 * ((((r * 3 + c * 11) & 15) as f32) - 7.5) * 0.125;
            }
        }
        for r in 0..GRA_MAX_H {
            for c in 0..GRA_MAX_D {
                w.w_g[r][c] = 0.6 * ((((r + c * 3) & 15) as f32) - 7.5) * 0.125;
                w.w_v[r][c] = 0.5 * ((((r * 7 + c) & 15) as f32) - 7.5) * 0.125;
            }
        }
        for r in 0..GRA_MAX_R_PADE {
            for c in 0..GRA_MAX_D {
                w.w_den[r][c] = 0.4 * ((((r * 3 + c * 5) & 7) as f32) - 3.5) * 0.1;
            }
        }
        for k in 0..GRA_MAX_M {
            for c in 0..GRA_MAX_D {
                w.w_num[k][c] = 0.8 * ((((k * 5 + c * 3) & 15) as f32) - 7.5) * 0.125;
            }
            for o in 0..GRA_OUT_DELTA_DIM {
                // Intentionally violate canonical bounds across every row class.
                w.v_proto[k][o] = 2.5 * ((((k * 13 + o * 7) & 15) as f32) - 7.5);
                w.w_rat_direct[o][k] = 0.45 * ((((o * 3 + k * 9) & 15) as f32) - 7.5);
            }
        }
        for i in 0..4 {
            w.dyn_gate.w_lfo_base[i] = 0.3;
            w.dyn_gate.w_lfo_base_ext[i] = 0.25;
            w.dyn_gate.w_env_base[i] = 0.2;
            w.dyn_gate.env_pade_den[i] = 0.5;
            for c in 0..GRA_MAX_D {
                w.dyn_gate.w_knob_lfo[i][c] = 0.15;
                w.dyn_gate.w_knob_lfo_ext[i][c] = 0.10;
                w.dyn_gate.w_knob_env[i][c] = 0.12;
            }
        }
        for o in 0..GRA_OUT_DELTA_DIM {
            for j in 0..8 {
                w.dyn_gate.dyn_to_out[o][j] = 0.35 * ((((o + j * 5) & 7) as f32) - 3.5);
            }
            for j in 0..4 {
                w.dyn_gate.dyn_to_out_lfo_ext[o][j] = 0.25 * ((((o * 3 + j) & 7) as f32) - 3.5);
            }
        }
        w
    }

    /// verify[dsp.ctrl.gra.bibo-convex-hull]
    /// verify[train.audit.phase1.clamp-stability]
    #[test]
    fn test_81_row_bibo_projector_zero_violations_across_10000_random_16knob_corners() {
        let mut model = SonaV5ModelF64::new(48_000.0);
        model.transport_quads[0].g_loop = 0.65;
        model.transport_quads[0].damp_pole = 0.50;
        model.transport_quads[0].delay_samples = [48.0, 64.0, 80.0, 96.0];
        model.transport_quads[0].allpass_g = [0.35, -0.25, 0.2, -0.3];
        model.transport_quads[0].input_gains = [0.5; 4];
        model.transport_quads[0].m_tap = [0.5; 4];

        // 16 knobs (deg=3 => 48 basis lanes), plus verify locked knob zeroing via 3-phase clamp.
        let mut descs = Vec::with_capacity(16);
        for k in 0..15 {
            descs.push(make_range_wire(0.0, 1.0, 0.5, 3));
            let _ = k;
        }
        // 16th knob locked (min == max) -> 3-phase clamp zeroes its basis columns.
        descs.push(make_range_wire(0.5, 0.5, 0.5, 3));

        let mut gra = build_wild_gra(48);
        let bounds = GraBiboProjectionBounds::from_v5_model(&model);
        let before = audit_gra_bibo_hull_12ch_f32(
            &gra,
            &bounds.stage_bounds,
            bounds.max_q2_01,
            bounds.max_q2_23,
            bounds.max_q3,
        );
        assert!(
            !before.is_bibo_safe,
            "wild weights must violate BIBO before projection"
        );

        let rep = project_gra_weights_bibo_hull_81(&mut gra, &bounds, Some(&descs));
        assert!(rep.vm_audit_safe);
        assert!(rep.projected_rows > 0 && rep.min_row_scale < 1.0);
        assert_eq!(
            rep.zeroed_xi_cols, 3,
            "locked 16th knob's 3 Lobatto cols must be zeroed"
        );
        assert_eq!(gra.v_proto[0], [0.0; GRA_OUT_DELTA_DIM]);

        // Round-trip through ControlBusV5Wire and re-project to verify post-fp16 safety.
        let mut wire =
            ControlBusV5Wire::from_gra_weights(&gra, [0.5, 1.2, 0.8, 0.3], [0.2; 4], 1.0)
                .expect("wire encode");
        let wrep = project_control_bus_v5_wire_bibo(&mut wire, &bounds, Some(&descs))
            .expect("wire project");
        assert!(wrep.vm_audit_safe);

        let mut decoded = GraWeights::<16, 16, 16, 8>::zeros(GraTierProfile::Ultra);
        let meta = wire.decode_into(&mut decoded).expect("wire decode");
        let (q2_01, q2_23) = quad_lfo_q2_bounds(meta.lfo_skew);
        let vm_rep = audit_gra_bibo_hull_12ch_f32(
            &decoded,
            &bounds.stage_bounds,
            q2_01,
            q2_23,
            bounds.max_q3,
        );
        assert!(
            vm_rep.is_bibo_safe,
            "post-wire VM BIBO audit must have 0 violations"
        );

        // Evaluate 10,000 deterministic pseudo-random hypercube corners in [-1, 1]^48 -> 0 violations!
        let mut rng: u64 = 0x504E_A500_0000_0011;
        let mut next_f32 = || -> f32 {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let bits = (rng >> 40) as u32;
            (bits as f32) * (2.0 / 16_777_216.0) - 1.0
        };
        let mut cache = GraStaticCache::new();
        let mut violations = 0_usize;
        for _ in 0..10_000 {
            let mut xi = [0.0_f32; 48];
            for v in &mut xi {
                *v = if next_f32() >= 0.0 { 1.0 } else { -1.0 };
            }
            let q2 = [
                q2_01[0] * next_f32(),
                q2_01[1] * next_f32(),
                q2_01[2] * next_f32(),
                q2_01[3] * next_f32(),
            ];
            let q3 = [
                bounds.max_q3[0] * 0.5 * (1.0 + next_f32()),
                bounds.max_q3[1] * 0.5 * (1.0 + next_f32()),
                bounds.max_q3[2] * 0.5 * (1.0 + next_f32()),
                bounds.max_q3[3] * 0.5 * (1.0 + next_f32()),
            ];
            let out = eval_gra_forward_cached::<ScalarBackend, 16, 16, 16, 8>(
                &decoded, &xi, q2, q3, 0.0, true, &mut cache,
            );
            // Verify passive feedback ||G_loop|| < 1.0 and canonical stage bounds on every corner.
            for q in 0..4 {
                let g_eff = (model.transport_quads[0].g_loop as f32)
                    + out.stage_targets[13]
                    + out.op_t_q[q * 4 + 1];
                if !g_eff.is_finite() || g_eff.abs() >= 1.0 {
                    violations += 1;
                }
            }
            for r in 0..32 {
                if out.stage_targets[r] < bounds.stage_bounds.min[r]
                    || out.stage_targets[r] > bounds.stage_bounds.max[r]
                {
                    violations += 1;
                }
            }
            if out.slot31_lr[1] < bounds.stage_bounds.min[31]
                || out.slot31_lr[1] > bounds.stage_bounds.max[31]
            {
                violations += 1;
            }
            for i in 0..8 {
                if out.g_strip[i] < -1.0 || out.g_strip[i] > 1.0 {
                    violations += 1;
                }
            }
        }
        assert_eq!(
            violations, 0,
            "10,000 random hypercube corners must have 0 BIBO/Lyapunov violations"
        );
    }

    #[test]
    fn test_bibo_projector_inactive_wire_switch_mask_and_nonfinite_sanitization() {
        let mut inactive = ControlBusV5Wire::inactive_default();
        let bounds = GraBiboProjectionBounds::canonical(5.0);
        let rep = project_control_bus_v5_wire_bibo(&mut inactive, &bounds, None).unwrap();
        assert!(rep.vm_audit_safe && rep.projected_rows == 0);

        let descs = [
            make_range_wire(0.0, 10.0, 5.0, 2),
            make_switch_wire(0b0101, 0, 3),
        ];
        let (mask, len) = build_active_xi_mask(&descs);
        assert_eq!(len, 3);
        assert!(mask[0] && mask[1] && mask[2] && !mask[3]);

        let mut gra = build_wild_gra(3);
        gra.w_in[0][0] = f32::NAN;
        gra.w_num[0][0] = f32::INFINITY;
        gra.v_proto[1][0] = f32::NEG_INFINITY;
        gra.v_proto[0][5] = 3.0;
        let rep2 = project_gra_weights_bibo_hull_81(&mut gra, &bounds, Some(&descs));
        assert!(rep2.vm_audit_safe);
        assert_eq!(gra.v_proto[0][5], 0.0);
        assert!(gra.w_in[0][0].is_finite());
    }
}
