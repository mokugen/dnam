//! SONA v4.0 4-lane `CoreQuad` kernels (`TPT-SVF` -> Selective-Duhem `ParaLRU` + Stereo Link ->
//! `g_pre` / Sag -> `AlgADAA1(4096, NR3)` + $C^2$ Wavefolder -> `SE-Bus` -> Bounded Cross-Lane `GLU`)
//! and M/S input coupling (`ref[dsp.op-n.core.matryoshka-blocks]`, `ref[dsp.op-n.core.interblock-tiles]`).

pub mod dynamics;
pub mod v4;

use crate::simd::{KernelVec4, StereoVec8};

pub use dynamics::{
    G_PRE_E_MAX, MAX_G_PRE_GAIN, SE_BUS_ABS_MAX, eval_bounded_glu_stereo8, eval_g_pre_stereo8,
    eval_g_pre_vec4, eval_se_bus_gain_stereo8, eval_se_bus_gain_vec4,
};
pub use v4::{
    CoreQuadV4BackHoistedStereo8, CoreQuadV4Block0StateStereo8, CoreQuadV4ChunkHoistedStereo8,
    CoreQuadV4FrontHoistedStereo8, CoreQuadV4LinearBypassHoistedStereo8,
    CoreQuadV4MasterOutStereo8, CoreQuadV4OutputStereo8, CoreQuadV4ParamsStereo4, MAX_ADAA_DRIVE,
    MAX_E_TILDE_ABS, MAX_GLU_MIX, MAX_LRU_BIAS_DRIVE, MAX_OUT_GAIN,
    eval_core_quad_v4_back_chunk_live_stereo8, eval_core_quad_v4_back_chunk_master_stereo8,
    eval_core_quad_v4_front_chunk_stereo8, eval_core_quad_v4_phs_front_chunk_stereo8,
    rect_sign_from_mask, step_core_quad_v4_back_hoisted_stereo8,
    step_core_quad_v4_back_master_hoisted_stereo8, step_core_quad_v4_front_hoisted_stereo8,
    step_core_quad_v4_hoisted_stereo8, step_core_quad_v4_lin_bypass_hoisted_stereo8,
    step_core_quad_v4_master_hoisted_stereo8, step_core_quad_v4_master_stereo8,
    step_core_quad_v4_phs_front_hoisted_stereo8, step_core_quad_v4_phs_hoisted_stereo8,
    step_core_quad_v4_phs_lin_bypass_hoisted_stereo8, step_core_quad_v4_phs_master_hoisted_stereo8,
    step_core_quad_v4_phs_master_stereo8, step_core_quad_v4_phs_stereo8, step_core_quad_v4_stereo8,
};

/// Minimum positive power-supply sag gain floor protecting the `AlgADAA1` linear drive path.
pub const MIN_SAG_GAIN: f32 = 0.05;

const _: () = assert!(MIN_SAG_GAIN > 0.0 && MIN_SAG_GAIN < 1.0);

/// Couples voltage-normalized stereo Mid/Side input drive `(u_mid, u_side)` into an accumulated
/// inter-block `CoreQuad` input register (`ref[dsp.op-n.core.interblock-tiles]`).
///
/// Evaluates `u_acc_L + in_mid_weight * u_mid + in_side_weight * u_side` and
/// `u_acc_R + in_mid_weight * u_mid - in_side_weight * u_side` with `0-ULP` Mechanism A2
/// sign-flip conjugation invariance.
#[inline(always)]
#[must_use]
pub fn couple_ms_input_stereo8<S: StereoVec8>(
    u_acc: S,
    u_in_l: f32,
    u_in_r: f32,
    in_mid_weight: S::Half,
    in_side_weight: S::Half,
) -> S {
    let u_mid = S::Half::splat(0.5 * (u_in_l + u_in_r));
    let u_side = S::Half::splat(0.5 * (u_in_l - u_in_r));
    let (acc_l, acc_r) = u_acc.into_lr();
    let out_l = acc_l.fma(in_mid_weight, u_mid).fma(in_side_weight, u_side);
    let out_r = acc_r.fma(in_mid_weight, u_mid).fms(in_side_weight, u_side);
    S::from_lr(out_l, out_r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::{GpuVec4, InterleavedStereo8, KernelVec4};
    use crate::sona_core::paralru::apply_stereo_link_stereo8;

    /// verify[dsp.router.mid-side-input]
    /// verify[dsp.router.stereo-link-detector]
    #[test]
    fn test_couple_ms_input_zero_dc_and_stereo_link_convergence() {
        let mid_w = GpuVec4::splat(0.7);
        let side_w = GpuVec4::splat(-0.4);
        for z in [0.0_f32, -0.0_f32] {
            let u = couple_ms_input_stereo8(InterleavedStereo8::splat(z), z, -z, mid_w, side_w);
            let (ul, ur) = u.into_lr();
            assert_eq!(ul.to_array(), [0.0; 4]);
            assert_eq!(ur.to_array(), [0.0; 4]);
        }

        let u = couple_ms_input_stereo8(
            InterleavedStereo8::zero(),
            2.0,
            -1.0,
            GpuVec4::splat(0.5),
            GpuVec4::splat(0.8),
        );
        let (ul, ur) = u.into_lr();
        // u_mid = 0.5, u_side = 1.5 -> L = 0.25 + 1.2 = 1.45, R = 0.25 - 1.2 = -0.95
        assert!((ul.to_array()[0] - 1.45).abs() < 1.0e-6);
        assert!((ur.to_array()[0] - (-0.95)).abs() < 1.0e-6);

        let linked = apply_stereo_link_stereo8(u, GpuVec4::splat(1.0));
        let (ll, lr) = linked.into_lr();
        for lane in 0..4 {
            assert!((ll.to_array()[lane] - lr.to_array()[lane]).abs() < 1.0e-6);
        }
    }
}
