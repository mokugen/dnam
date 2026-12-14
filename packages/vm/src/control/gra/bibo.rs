//! Analytical `O(P + M)` Cauchy–Schwarz + `1.5-Entmax` convex-hull BIBO verifier
//! (`audit_gra_bibo_hull_f32`, `#![no_std]`, `!alloc`, `0 FDIV`, `0 FSQRT`,
//! `ref[dsp.ctrl.gra.bibo-convex-hull]`).

#![forbid(unsafe_code)]

use core::f32::consts::PI;

use crate::math::{clamp_finite_f32, recip_nr3_pos_f32, rsqrt_nr3_f32};

use super::entmax::GRA_MAX_M;
use super::eval::GraWeights;
use super::{
    GRA_MAX_D, GRA_MAX_H, GRA_MAX_R_PADE, GRA_MAX_XI, GRA_NUM_OP_T_MODS, GRA_NUM_STRIPS,
    GRA_OFF_G_STRIP, GRA_OFF_OP_T_Q, GRA_OFF_SLOT31_R, GRA_OUT_DELTA_DIM, PADE_DEN_MIN,
    STAGE_TARGET_SLOTS_COUNT, TRUST_RAD_MAX, TRUST_RAD_MIN,
};

const UPPER_SLACK_F32: f32 = 1.000_01_f32;

/// Canonical `SONA v5.0` stability bounds for `stage_targets[0..32]` in `binary32`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraStageTargetBoundsF32 {
    pub min: [f32; STAGE_TARGET_SLOTS_COUNT],
    pub max: [f32; STAGE_TARGET_SLOTS_COUNT],
}

impl GraStageTargetBoundsF32 {
    /// Returns normative `SONA v5.0` stage-target bounds (`slots 10..=11` highway gains in
    /// `[-1.5, +1.5]` octaves, `slot 22` `op_t_refl_gain_mod` in `[-1.0, +1.0]`, `slot 30`
    /// `sense_vca_log_bias_delta` in `[-5.0, +4.0]` octaves, `slot 31` stereo AM in `[-4.0, +4.0]`).
    #[must_use]
    pub const fn canonical_v5(min_tau_samp: f32) -> Self {
        let floor = if min_tau_samp > 5.0 {
            min_tau_samp
        } else {
            5.0
        };
        let delay_neg = -(240_000.0 - floor);
        let mut min = [0.0_f32; STAGE_TARGET_SLOTS_COUNT];
        let mut max = [0.0_f32; STAGE_TARGET_SLOTS_COUNT];
        min[0] = -3.0;
        max[0] = 3.0;
        min[1] = -0.8;
        max[1] = 1.5;
        min[2] = -1.5;
        max[2] = 1.5;
        min[3] = -1.5;
        max[3] = 1.5;
        min[4] = -1.5;
        max[4] = 1.5;
        min[5] = -1.5;
        max[5] = 1.5;
        min[6] = -2.0;
        max[6] = 2.0;
        min[7] = -2.0;
        max[7] = 2.0;
        min[8] = -2.0;
        max[8] = 2.0;
        min[9] = -2.0;
        max[9] = 2.0;
        min[10] = -1.5;
        max[10] = 1.5;
        min[11] = -1.5;
        max[11] = 1.5;
        min[12] = if delay_neg < -1.0 { delay_neg } else { -1.0 };
        max[12] = 240_000.0;
        min[13] = -1.998;
        max[13] = 1.998;
        min[14] = -PI;
        max[14] = PI;
        min[15] = -1.0;
        max[15] = 1.0;
        min[16] = -1.0;
        max[16] = 1.0;
        min[17] = -3.0;
        max[17] = 3.0;
        min[18] = -64.0;
        max[18] = 64.0;
        min[19] = -16.0;
        max[19] = 16.0;
        min[20] = -4.0;
        max[20] = 4.0;
        min[21] = -1.0;
        max[21] = 0.999_95;
        min[22] = -1.0;
        max[22] = 1.0;
        min[23] = -4.0;
        max[23] = 4.0;
        min[24] = -1.0;
        max[24] = 1.0;
        min[25] = -0.75;
        max[25] = 0.75;
        min[26] = -1.0;
        max[26] = 1.0;
        min[27] = -1.0;
        max[27] = 0.9999;
        min[28] = -16.0;
        max[28] = 16.0;
        min[29] = -4.0;
        max[29] = 4.0;
        min[30] = -5.0;
        max[30] = 4.0;
        min[31] = -4.0;
        max[31] = 4.0;
        Self { min, max }
    }

    /// Alias for [`Self::canonical_v5`].
    #[must_use]
    pub const fn canonical_v4(min_tau_samp: f32) -> Self {
        Self::canonical_v5(min_tau_samp)
    }
}

/// Fixed-size `#![no_std]` + `!alloc` analytical `O(P + M)` convex-hull BIBO report.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraBiboReportF32 {
    pub is_bibo_safe: bool,
    pub y_rat_bound: [f32; GRA_MAX_M],
    pub attn_min: [f32; GRA_OUT_DELTA_DIM],
    pub attn_max: [f32; GRA_OUT_DELTA_DIM],
    pub total_min: [f32; GRA_OUT_DELTA_DIM],
    pub total_max: [f32; GRA_OUT_DELTA_DIM],
    pub violating_slots: [bool; GRA_OUT_DELTA_DIM],
    pub violating_count: usize,
}

#[inline(always)]
fn sqrt_upper_nr3_f32(sq: f32) -> f32 {
    if !sq.is_finite() {
        return f32::INFINITY;
    }
    if sq <= 0.0_f32 {
        return 0.0_f32;
    }
    (sq * rsqrt_nr3_f32(sq)) * UPPER_SLACK_F32
}

#[inline]
fn blockwise_cauchy_schwarz_norm_f32(row: &[f32], d: usize) -> f32 {
    let mut sum = 0.0_f32;
    for b in 0..(d / 4) {
        let base = b * 4;
        let sq = row[base] * row[base]
            + row[base + 1] * row[base + 1]
            + row[base + 2] * row[base + 2]
            + row[base + 3] * row[base + 3];
        sum += sqrt_upper_nr3_f32(sq);
    }
    sum
}

#[inline]
fn slice_all_finite(vals: &[f32]) -> bool {
    vals.iter().all(|v| v.is_finite())
}

/// Computes analytical `|q2|` bounds `(max_q2_01, max_q2_23)` from Chebyshev-2 skew parameters
/// across the Quad-LFO bank (`|c_mod| <= 1 + |skew|`, `|s_mod| <= 1 + |skew|`).
#[must_use]
pub fn quad_lfo_q2_bounds(lfo_skew: [f32; 4]) -> ([f32; 4], [f32; 4]) {
    let s = lfo_skew.map(|v| clamp_finite_f32(v, -1.0, 1.0, 0.0).abs());
    (
        [1.0 + s[0], 1.0 + s[0], 1.0 + s[1], 1.0 + s[1]],
        [1.0 + s[2], 1.0 + s[2], 1.0 + s[3], 1.0 + s[3]],
    )
}

/// Audits global BIBO stability across all `3^P` control-space corners in `O(P + M)` time
/// over the full `12`-channel dynamic basis (`8` LFO quadrature channels across `4` oscillators +
/// `4` Padé-gated envelopes) and all `67` delta outputs (`0 FDIV`, `0 FSQRT`, `!alloc`,
/// `ref[dsp.ctrl.gra.bibo-convex-hull]`).
#[must_use]
pub fn audit_gra_bibo_hull_12ch_f32<
    const D_CAP: usize,
    const H_CAP: usize,
    const M_CAP: usize,
    const R_CAP: usize,
>(
    weights: &GraWeights<D_CAP, H_CAP, M_CAP, R_CAP>,
    bounds: &GraStageTargetBoundsF32,
    max_q2_01: [f32; 4],
    max_q2_23: [f32; 4],
    max_q3: [f32; 4],
) -> GraBiboReportF32 {
    let (d_prof, h_prof, m_prof, r_prof) = weights.profile.dims();
    let d = d_prof.min(D_CAP).min(GRA_MAX_D);
    let h = h_prof.min(H_CAP).min(GRA_MAX_H);
    let m = m_prof.min(M_CAP).min(GRA_MAX_M);
    let r_pade = r_prof.min(R_CAP).min(GRA_MAX_R_PADE);
    let xi_dim = usize::from(weights.xi_dim).min(GRA_MAX_XI);

    let quad_ext = weights.dyn_gate.quad_lfo_active;
    let mut all_inputs_finite = weights.trust_radius.is_finite()
        && weights.anchor_margin.is_finite()
        && weights.dyn_gate.alpha_up.is_finite()
        && weights.dyn_gate.alpha_dn.is_finite()
        && slice_all_finite(&weights.dyn_gate.lfo_rate_knob[..d]);
    if quad_ext {
        for j in 0..3 {
            all_inputs_finite &= slice_all_finite(&weights.dyn_gate.lfo_rate_knobs_ext[j][..d]);
        }
        all_inputs_finite &= slice_all_finite(&weights.dyn_gate.lfo_alpha_up_3k)
            && slice_all_finite(&weights.dyn_gate.lfo_alpha_dn_3k)
            && slice_all_finite(&weights.dyn_gate.lfo_fm_lt);
    }
    for row in 0..d {
        all_inputs_finite &= slice_all_finite(&weights.w_in[row][..xi_dim])
            && slice_all_finite(&weights.w_o[row][..h]);
    }
    for row in 0..h {
        all_inputs_finite &=
            slice_all_finite(&weights.w_g[row][..d]) && slice_all_finite(&weights.w_v[row][..d]);
    }
    for r in 0..r_pade {
        all_inputs_finite &= slice_all_finite(&weights.w_den[r][..d]);
    }

    let r_trust = clamp_finite_f32(weights.trust_radius, TRUST_RAD_MIN, TRUST_RAD_MAX, 2.0);

    let mut y_rat_bound = [0.0_f32; GRA_MAX_M];
    for k in 0..m {
        all_inputs_finite &= slice_all_finite(&weights.w_num[k][..d]);
        let grp = weights.profile.pade_group(k);
        let den_bnd = if grp < r_pade {
            blockwise_cauchy_schwarz_norm_f32(&weights.w_den[grp], d) * r_trust
        } else {
            0.0_f32
        };
        let eff_den = (1.0_f32 - den_bnd).max(1.0_f32 + PADE_DEN_MIN);
        let rho_grp_max = recip_nr3_pos_f32(eff_den) * UPPER_SLACK_F32;
        let bnorm = blockwise_cauchy_schwarz_norm_f32(&weights.w_num[k], d);
        y_rat_bound[k] = rho_grp_max * bnorm * r_trust;
    }

    let mut dyn_bound = [0.0_f32; 8];
    let mut dyn_bound_ext = [0.0_f32; 4];
    for i in 0..4 {
        all_inputs_finite &= slice_all_finite(&weights.dyn_gate.w_knob_lfo[i][..d])
            && slice_all_finite(&weights.dyn_gate.w_knob_env[i][..d])
            && weights.dyn_gate.w_lfo_base[i].is_finite()
            && weights.dyn_gate.w_env_base[i].is_finite()
            && max_q2_01[i].is_finite()
            && max_q3[i].is_finite()
            && weights.dyn_gate.env_pade_den[i].is_finite();

        let q2_gain = weights.dyn_gate.w_lfo_base[i].abs()
            + blockwise_cauchy_schwarz_norm_f32(&weights.dyn_gate.w_knob_lfo[i], d) * r_trust;
        dyn_bound[i] = if max_q2_01[i].is_finite() {
            q2_gain * max_q2_01[i].abs()
        } else {
            f32::NAN
        };

        if quad_ext {
            all_inputs_finite &= slice_all_finite(&weights.dyn_gate.w_knob_lfo_ext[i][..d])
                && weights.dyn_gate.w_lfo_base_ext[i].is_finite()
                && max_q2_23[i].is_finite();
            let q2e_gain = weights.dyn_gate.w_lfo_base_ext[i].abs()
                + blockwise_cauchy_schwarz_norm_f32(&weights.dyn_gate.w_knob_lfo_ext[i], d)
                    * r_trust;
            dyn_bound_ext[i] = if max_q2_23[i].is_finite() {
                q2e_gain * max_q2_23[i].abs()
            } else {
                f32::NAN
            };
        }

        let q3_gain = weights.dyn_gate.w_env_base[i].abs()
            + blockwise_cauchy_schwarz_norm_f32(&weights.dyn_gate.w_knob_env[i], d) * r_trust;
        dyn_bound[4 + i] = if max_q3[i].is_finite() && weights.dyn_gate.env_pade_den[i].is_finite()
        {
            let q3_lim = max_q3[i].abs();
            let d_env = weights.dyn_gate.env_pade_den[i].max(0.0_f32);
            let q3_pade_bnd =
                q3_lim * recip_nr3_pos_f32(1.0_f32 + d_env * q3_lim) * UPPER_SLACK_F32;
            q3_gain * q3_pade_bnd
        } else {
            f32::NAN
        };
    }

    let mut attn_min = [0.0_f32; GRA_OUT_DELTA_DIM];
    let mut attn_max = [0.0_f32; GRA_OUT_DELTA_DIM];
    let mut total_min = [0.0_f32; GRA_OUT_DELTA_DIM];
    let mut total_max = [0.0_f32; GRA_OUT_DELTA_DIM];
    let mut violating_slots = [false; GRA_OUT_DELTA_DIM];
    let mut violating_count = 0_usize;

    for r in 0..GRA_OUT_DELTA_DIM {
        all_inputs_finite &= slice_all_finite(&weights.w_rat_direct[r][..m])
            && slice_all_finite(&weights.dyn_gate.dyn_to_out[r]);
        if quad_ext {
            all_inputs_finite &= slice_all_finite(&weights.dyn_gate.dyn_to_out_lfo_ext[r]);
        }
        let mut lo = 0.0_f32;
        let mut hi = 0.0_f32;
        let mut finite = weights.v_proto[0][r].is_finite();
        for k in 1..m {
            let v = weights.v_proto[k][r];
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
            } else {
                finite = false;
            }
        }
        if !finite {
            lo = f32::NAN;
            hi = f32::NAN;
        }
        attn_min[r] = lo;
        attn_max[r] = hi;

        let mut rat_bnd = 0.0_f32;
        if weights.has_rat_direct {
            for k in 0..m {
                rat_bnd += weights.w_rat_direct[r][k].abs() * y_rat_bound[k];
            }
        }
        let mut dyn_bnd = 0.0_f32;
        for (j, &db) in dyn_bound.iter().enumerate() {
            dyn_bnd += weights.dyn_gate.dyn_to_out[r][j].abs() * db;
        }
        if quad_ext {
            for (j, &db) in dyn_bound_ext.iter().enumerate() {
                dyn_bnd += weights.dyn_gate.dyn_to_out_lfo_ext[r][j].abs() * db;
            }
        }

        let t_lo = lo - rat_bnd - dyn_bnd;
        let t_hi = hi + rat_bnd + dyn_bnd;
        total_min[r] = t_lo;
        total_max[r] = t_hi;

        let ok = if !all_inputs_finite || !t_lo.is_finite() || !t_hi.is_finite() {
            false
        } else if r < STAGE_TARGET_SLOTS_COUNT {
            t_lo >= bounds.min[r] && t_hi <= bounds.max[r]
        } else if r == GRA_OFF_SLOT31_R {
            t_lo >= bounds.min[31] && t_hi <= bounds.max[31]
        } else if (GRA_OFF_G_STRIP..GRA_OFF_G_STRIP + GRA_NUM_STRIPS).contains(&r) {
            t_lo >= -1.0_f32 && t_hi <= 1.0_f32
        } else if (GRA_OFF_OP_T_Q..GRA_OFF_OP_T_Q + GRA_NUM_OP_T_MODS).contains(&r) {
            t_lo >= -4.0_f32 && t_hi <= 4.0_f32
        } else {
            t_lo >= -16.0_f32 && t_hi <= 16.0_f32
        };
        if !ok {
            violating_slots[r] = true;
            violating_count += 1;
        }
    }

    GraBiboReportF32 {
        is_bibo_safe: all_inputs_finite && violating_count == 0,
        y_rat_bound,
        attn_min,
        attn_max,
        total_min,
        total_max,
        violating_slots,
        violating_count,
    }
}

/// Evaluates analytical `O(P + M)` global BIBO hull across `8` base dynamic channels (plus
/// extended LFO `2..3` channels derived from `lfo_skew_ext` whenever `quad_lfo_active` is set).
#[must_use]
pub fn audit_gra_bibo_hull_f32<
    const D_CAP: usize,
    const H_CAP: usize,
    const M_CAP: usize,
    const R_CAP: usize,
>(
    weights: &GraWeights<D_CAP, H_CAP, M_CAP, R_CAP>,
    bounds: &GraStageTargetBoundsF32,
    max_q2: [f32; 4],
    max_q3: [f32; 4],
) -> GraBiboReportF32 {
    let max_q2_23 = if weights.dyn_gate.quad_lfo_active {
        let s2 = clamp_finite_f32(weights.dyn_gate.lfo_skew_ext[0], -1.0, 1.0, 0.0).abs();
        let s3 = clamp_finite_f32(weights.dyn_gate.lfo_skew_ext[1], -1.0, 1.0, 0.0).abs();
        [1.0 + s2, 1.0 + s2, 1.0 + s3, 1.0 + s3]
    } else {
        [0.0; 4]
    };
    audit_gra_bibo_hull_12ch_f32(weights, bounds, max_q2, max_q2_23, max_q3)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::control::gra::GraTierProfile;
    use crate::control::gra::eval::{GraStaticCache, eval_gra_forward_cached};
    use crate::math::ScalarBackend;

    fn sample_bounded_weights(profile: GraTierProfile, xi_dim: usize) -> GraWeights<16, 16, 16, 8> {
        let mut w = GraWeights::<16, 16, 16, 8>::zeros(profile);
        w.active = true;
        w.xi_dim = xi_dim as u8;
        w.trust_radius = 1.25;
        w.anchor_margin = 1.0;
        let (d, h, m, r_pade) = profile.dims();
        for row in 0..d {
            for col in 0..xi_dim {
                w.w_in[row][col] = 0.25 * ((((row * 3 + col * 5) & 7) as f32) - 3.5) * 0.2;
            }
        }
        for row in 0..h {
            for col in 0..d {
                w.w_g[row][col] = 0.3 * ((((row + col * 2) & 7) as f32) - 3.5) * 0.2;
                w.w_v[row][col] = 0.25 * ((((row * 2 + col) & 7) as f32) - 3.5) * 0.2;
                w.w_o[col][row] = 0.2 * ((((row * 5 + col * 3) & 7) as f32) - 3.5) * 0.2;
            }
        }
        for r in 0..r_pade {
            for col in 0..d {
                w.w_den[r][col] = 0.4 * ((((r + col * 3) & 7) as f32) - 3.5) * 0.2;
            }
        }
        for k in 0..m {
            for col in 0..d {
                w.w_num[k][col] = 0.45 * ((((k * 3 + col) & 7) as f32) - 3.5) * 0.2;
            }
            if k > 0 {
                for o in 0..GRA_OUT_DELTA_DIM {
                    w.v_proto[k][o] = 0.08 * ((((k * 7 + o * 5) & 7) as f32) - 3.5);
                }
            }
        }
        for o in 0..GRA_OUT_DELTA_DIM {
            for j in 0..8 {
                w.dyn_gate.dyn_to_out[o][j] = 0.02 * ((((o + j * 3) & 7) as f32) - 3.5);
            }
        }
        for i in 0..4 {
            w.dyn_gate.env_pade_den[i] = 0.5;
            for col in 0..d {
                w.dyn_gate.w_knob_lfo[i][col] = 0.1 * ((((i + col) & 7) as f32) - 3.5) * 0.2;
                w.dyn_gate.w_knob_env[i][col] = 0.1 * ((((i * 3 + col) & 7) as f32) - 3.5) * 0.2;
            }
        }
        w.enforce_anchor_invariant();
        w
    }

    /// verify[dsp.ctrl.gra.bibo-convex-hull]
    #[test]
    fn verify_bibo_hull_encloses_all_81_corners_and_1e9_inputs() {
        let w = sample_bounded_weights(GraTierProfile::Lite, 4);
        let bounds = GraStageTargetBoundsF32::canonical_v4(5.0);
        let q2_max = [1.0_f32; 4];
        let q3_max = [1.5_f32; 4];
        let report = audit_gra_bibo_hull_f32(&w, &bounds, q2_max, q3_max);
        assert!(report.is_bibo_safe, "violating={}", report.violating_count);

        let mut cache = GraStaticCache::new();
        // Exhaustive 3^4 = 81 control-space corners (`-1, 0, +1`) + extreme ±1e9 (`REQ-7.2`).
        for mask in 0_usize..81 {
            let mut rem = mask;
            let mut xi = [0.0_f32; 4];
            for slot in &mut xi {
                let d = rem % 3;
                rem /= 3;
                *slot = match d {
                    0 => -1.0,
                    1 => 0.0,
                    _ => 1.0,
                };
            }
            let out = eval_gra_forward_cached::<ScalarBackend, 16, 16, 16, 8>(
                &w,
                &xi,
                [1.0, -1.0, 1.0, -1.0],
                [1.5, 1.5, 1.5, 1.5],
                0.0,
                true,
                &mut cache,
            );
            for i in 0..32 {
                assert!(out.stage_targets[i] >= report.total_min[i]);
                assert!(out.stage_targets[i] <= report.total_max[i]);
            }
            assert!(
                out.slot31_lr[1] >= report.total_min[32]
                    && out.slot31_lr[1] <= report.total_max[32]
            );
            for i in 0..16 {
                assert!(out.z_stage[i] >= report.total_min[33 + i]);
                assert!(out.z_stage[i] <= report.total_max[33 + i]);
            }
            for i in 0..8 {
                assert!(out.z_head[i] >= report.total_min[49 + i]);
                assert!(out.z_head[i] <= report.total_max[49 + i]);
            }
            for i in 0..8 {
                assert!(out.g_strip[i] >= report.total_min[GRA_OFF_G_STRIP + i]);
                assert!(out.g_strip[i] <= report.total_max[GRA_OFF_G_STRIP + i]);
            }
            for i in 0..16 {
                assert!(out.op_t_q[i] >= report.total_min[GRA_OFF_OP_T_Q + i]);
                assert!(out.op_t_q[i] <= report.total_max[GRA_OFF_OP_T_Q + i]);
            }
        }

        // `±1e9` (`REQ-7.2`) clamped inside `trust_radius` and bounded by hull.
        let out_1e9 = eval_gra_forward_cached::<ScalarBackend, 16, 16, 16, 8>(
            &w,
            &[1.0e9, -1.0e9, 1.0e9, -1.0e9],
            [-1.0, 1.0, -1.0, 1.0],
            [1.5, 1.5, 1.5, 1.5],
            0.0,
            true,
            &mut cache,
        );
        for (i, &val) in out_1e9.stage_targets.iter().enumerate() {
            assert!(val.is_finite());
            assert!(val >= report.total_min[i] && val <= report.total_max[i]);
        }

        // Reject out-of-range prototype & dynamic excursions cleanly across all 81 rows.
        let mut bad = w;
        bad.v_proto[1][32] = 4.5;
        bad.v_proto[1][GRA_OFF_G_STRIP + 2] = -1.25;
        let bad_report = audit_gra_bibo_hull_f32(&bad, &bounds, q2_max, q3_max);
        assert!(!bad_report.is_bibo_safe);
        assert!(bad_report.violating_slots[32]);
        assert!(bad_report.violating_slots[GRA_OFF_G_STRIP + 2]);
    }

    /// verify[dsp.ctrl.gra.bibo-convex-hull]
    #[test]
    fn verify_bibo_hull_proptest_random_inputs_always_enclosed() {
        let w = sample_bounded_weights(GraTierProfile::Lite, 4);
        let bounds = GraStageTargetBoundsF32::canonical_v4(5.0);
        let report = audit_gra_bibo_hull_f32(&w, &bounds, [1.0; 4], [2.0; 4]);
        assert!(report.is_bibo_safe);

        proptest!(ProptestConfig::with_cases(32), |(
            xi in prop::array::uniform4(-1.0e9_f32..=1.0e9_f32),
            q2 in prop::array::uniform4(-1.0_f32..=1.0_f32),
            q3 in prop::array::uniform4(0.0_f32..=2.0_f32),
        )| {
            let mut cache = GraStaticCache::new();
            let out = eval_gra_forward_cached::<ScalarBackend, 16, 16, 16, 8>(
                &w, &xi, q2, q3, 0.0, true, &mut cache
            );
            for (i, &val) in out.stage_targets.iter().enumerate() {
                prop_assert!(val >= report.total_min[i] && val <= report.total_max[i]);
            }
            prop_assert!(out.slot31_lr[1] >= report.total_min[32]);
            prop_assert!(out.slot31_lr[1] <= report.total_max[32]);
        });
    }

    #[test]
    fn test_bibo_hull_rejects_non_finite_weights_and_dynamic_bounds() {
        let base = sample_bounded_weights(GraTierProfile::Lite, 4);
        let bounds = GraStageTargetBoundsF32::canonical_v4(5.0);
        let q2_ok = [1.0_f32; 4];
        let q3_ok = [1.5_f32; 4];

        type MutFn = fn(&mut GraWeights<16, 16, 16, 8>);
        let cases: [(&str, MutFn, [f32; 4], [f32; 4]); 13] = [
            ("nan_w_den", |w| w.w_den[0][0] = f32::NAN, q2_ok, q3_ok),
            ("inf_w_in", |w| w.w_in[0][0] = f32::INFINITY, q2_ok, q3_ok),
            ("nan_w_g", |w| w.w_g[1][2] = f32::NAN, q2_ok, q3_ok),
            (
                "neg_inf_w_v",
                |w| w.w_v[2][1] = f32::NEG_INFINITY,
                q2_ok,
                q3_ok,
            ),
            ("nan_w_o", |w| w.w_o[3][0] = f32::NAN, q2_ok, q3_ok),
            (
                "nan_w_num_no_rat_direct",
                |w| {
                    w.has_rat_direct = false;
                    w.w_num[0][0] = f32::NAN;
                },
                q2_ok,
                q3_ok,
            ),
            (
                "inf_w_num_no_rat_direct",
                |w| {
                    w.has_rat_direct = false;
                    w.w_num[0][0] = f32::INFINITY;
                },
                q2_ok,
                q3_ok,
            ),
            (
                "neg_inf_w_num_no_rat_direct",
                |w| {
                    w.has_rat_direct = false;
                    w.w_num[0][0] = f32::NEG_INFINITY;
                },
                q2_ok,
                q3_ok,
            ),
            (
                "nan_w_rat_direct_no_rat_direct",
                |w| {
                    w.has_rat_direct = false;
                    w.w_rat_direct[0][0] = f32::NAN;
                },
                q2_ok,
                q3_ok,
            ),
            (
                "inf_dyn_to_out",
                |w| w.dyn_gate.dyn_to_out[0][0] = f32::INFINITY,
                [0.0; 4],
                [0.0; 4],
            ),
            (
                "nan_env_pade_den",
                |w| w.dyn_gate.env_pade_den[1] = f32::NAN,
                q2_ok,
                q3_ok,
            ),
            (
                "nan_max_q2",
                |w| w.dyn_gate.dyn_to_out = [[0.0; 8]; GRA_OUT_DELTA_DIM],
                [1.0, f32::NAN, 1.0, 1.0],
                q3_ok,
            ),
            (
                "inf_max_q3",
                |w| w.dyn_gate.dyn_to_out = [[0.0; 8]; GRA_OUT_DELTA_DIM],
                q2_ok,
                [1.5, 1.5, f32::INFINITY, 1.5],
            ),
        ];
        for (label, mutate_w, q2, q3) in cases {
            let mut w = base;
            mutate_w(&mut w);
            let rep = audit_gra_bibo_hull_f32(&w, &bounds, q2, q3);
            assert!(!rep.is_bibo_safe, "{label} must fail BIBO audit");
            assert_eq!(rep.violating_count, GRA_OUT_DELTA_DIM, "{label}");
        }
    }

    #[test]
    fn test_bibo_hull_uses_exact_per_group_pade_denominator_bound() {
        let mut w = GraWeights::<16, 16, 16, 8>::zeros(GraTierProfile::Lite);
        w.active = true;
        w.xi_dim = 2;
        w.trust_radius = 1.0;
        w.anchor_margin = 1.0;
        w.has_rat_direct = true;
        w.w_num[1][0] = 1.0;
        w.w_num[2][1] = 1.0;
        // `slot 1` min is `-0.8`: amplitude `0.5` is BIBO-safe at `rho = 1.0` when `w_den == 0`.
        w.w_rat_direct[1][1] = -0.5;
        let bounds = GraStageTargetBoundsF32::canonical_v4(5.0);
        let rep_zero_den = audit_gra_bibo_hull_f32(&w, &bounds, [0.0; 4], [0.0; 4]);
        assert!(rep_zero_den.is_bibo_safe);
        assert!(rep_zero_den.y_rat_bound[1] <= 1.01);
        assert!(rep_zero_den.y_rat_bound[2] <= 1.01);

        // Raising `w_den` on group 1 widens `y_rat_bound[1]` (`grp == 1`) without inflating `y_rat_bound[2]` (`grp == 2`).
        w.w_den[1][0] = 0.5;
        let rep_grp1_den = audit_gra_bibo_hull_f32(&w, &bounds, [0.0; 4], [0.0; 4]);
        assert!((rep_grp1_den.y_rat_bound[1] - 2.0).abs() < 0.02);
        assert!(rep_grp1_den.y_rat_bound[2] <= 1.01);
    }
}
