//! Stage 4 dynamic/inertia gate evaluation for `ControlBus v4 (GRA)` (`0 FDIV`, `0 FSQRT`,
//! `#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use crate::math::{
    MathBackend, SimdVec4, clamp_finite_f32, recip_nr3_pos_vec4, sanitize_finite_f32,
};

use super::super::entmax::canonicalize_zero_f32;
use super::{GraDynGateWeights, GraOutputsF32, GraStaticCache};

/// Evaluates Stage 4 dynamic/inertia modulation over `cache` across the `12`-channel dynamic
/// basis (`8` LFO quadrature channels across `4` oscillators + `4` Padé-gated envelopes) with
/// load-time sparse row gating (`0` wasted MACs when rows or extended LFOs are zero/idle).
#[inline(always)]
#[must_use]
pub fn eval_gra_dynamic_stage_12ch<B: MathBackend, const D_CAP: usize>(
    dyn_gate: &GraDynGateWeights<D_CAP>,
    cache: &GraStaticCache,
    q2_01: [f32; 4],
    q2_23: [f32; 4],
    q3: [f32; 4],
    lfo_rate_prev: f32,
) -> GraOutputsF32 {
    let q2s = q2_01.map(|v| canonicalize_zero_f32(sanitize_finite_f32(v)));
    let q3s = q3.map(|v| canonicalize_zero_f32(sanitize_finite_f32(v)));
    let rate_prev = canonicalize_zero_f32(sanitize_finite_f32(lfo_rate_prev));

    let alpha_up = clamp_finite_f32(dyn_gate.alpha_up, 1.0e-7, 1.0, 0.5);
    let alpha_dn = clamp_finite_f32(dyn_gate.alpha_dn, 1.0e-7, 1.0, 0.25);
    let alpha_slew = if cache.lfo_rate_target >= rate_prev {
        alpha_up
    } else {
        alpha_dn
    };
    let lfo_rate_next =
        canonicalize_zero_f32(rate_prev + alpha_slew * (cache.lfo_rate_target - rate_prev));

    let q3_den = [
        1.0_f32 + dyn_gate.env_pade_den[0].max(0.0) * q3s[0].abs(),
        1.0_f32 + dyn_gate.env_pade_den[1].max(0.0) * q3s[1].abs(),
        1.0_f32 + dyn_gate.env_pade_den[2].max(0.0) * q3s[2].abs(),
        1.0_f32 + dyn_gate.env_pade_den[3].max(0.0) * q3s[3].abs(),
    ];
    let q3_inv_den = recip_nr3_pos_vec4::<B>(B::Vec4::from_array(q3_den)).to_array();
    let mut dyn_vec = [0.0_f32; 8];
    for i in 0..4 {
        dyn_vec[i] = canonicalize_zero_f32(cache.q2_gain_base[i] * q2s[i]);
        dyn_vec[4 + i] = canonicalize_zero_f32(cache.q3_gain_base[i] * q3s[i] * q3_inv_den[i]);
    }

    let quad_ext = dyn_gate.quad_lfo_active;
    let dyn_lfo_ext = if quad_ext {
        let q2es = q2_23.map(|v| canonicalize_zero_f32(sanitize_finite_f32(v)));
        [
            canonicalize_zero_f32(cache.q2_gain_base_ext[0] * q2es[0]),
            canonicalize_zero_f32(cache.q2_gain_base_ext[1] * q2es[1]),
            canonicalize_zero_f32(cache.q2_gain_base_ext[2] * q2es[2]),
            canonicalize_zero_f32(cache.q2_gain_base_ext[3] * q2es[3]),
        ]
    } else {
        [0.0_f32; 4]
    };

    let mut flat = cache.static_flat;
    if dyn_gate.active_dyn_mask_built {
        let active_len = usize::from(dyn_gate.active_dyn_len).min(flat.len());
        for &row_u8 in &dyn_gate.active_dyn_rows[..active_len] {
            let out_idx = usize::from(row_u8);
            let mut acc = flat[out_idx];
            for (j, &dv) in dyn_vec.iter().enumerate() {
                acc += dyn_gate.dyn_to_out[out_idx][j] * dv;
            }
            if quad_ext {
                for (j, &dv) in dyn_lfo_ext.iter().enumerate() {
                    acc += dyn_gate.dyn_to_out_lfo_ext[out_idx][j] * dv;
                }
            }
            flat[out_idx] = canonicalize_zero_f32(acc);
        }
    } else {
        for (out_idx, dst) in flat.iter_mut().enumerate() {
            let mut acc = *dst;
            for (j, &dv) in dyn_vec.iter().enumerate() {
                acc += dyn_gate.dyn_to_out[out_idx][j] * dv;
            }
            if quad_ext {
                for (j, &dv) in dyn_lfo_ext.iter().enumerate() {
                    acc += dyn_gate.dyn_to_out_lfo_ext[out_idx][j] * dv;
                }
            }
            *dst = canonicalize_zero_f32(acc);
        }
    }

    GraOutputsF32::from_flat(&flat, lfo_rate_next)
}

/// Evaluates Stage 4 dynamic/inertia modulation over `cache` (`0` MACs in Stages 1–3).
#[must_use]
pub fn eval_gra_dynamic_stage<B: MathBackend, const D_CAP: usize>(
    dyn_gate: &GraDynGateWeights<D_CAP>,
    cache: &GraStaticCache,
    q2: [f32; 4],
    q3: [f32; 4],
    lfo_rate_prev: f32,
) -> GraOutputsF32 {
    eval_gra_dynamic_stage_12ch::<B, D_CAP>(dyn_gate, cache, q2, [0.0; 4], q3, lfo_rate_prev)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::ScalarBackend;

    #[test]
    fn test_eval_gra_dynamic_stage_zero_cache_is_zero() {
        let gate = GraDynGateWeights::<8>::zeros();
        let cache = GraStaticCache::new();
        let out = eval_gra_dynamic_stage::<ScalarBackend, 8>(
            &gate,
            &cache,
            [0.5, -0.5, 0.25, -0.25],
            [0.1, 0.2, 0.3, 0.4],
            0.0,
        );
        assert_eq!(out.stage_targets, [0.0; 32]);
        assert_eq!(out.lfo_rate_next, 0.0);
    }
}
