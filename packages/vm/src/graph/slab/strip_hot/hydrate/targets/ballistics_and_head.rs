//! Independent `0-FDIV` `3 kHz` `Log2TauAtk`/`Log2TauRel` ballistic retiming, exponential strip
//! gain / Strip-Highway ingress scales, dense `SO(8)`-closed `W_ro_head[8][2][28]` readout
//! modulation, and single-strip `apply_strip_ctrl_latch` orchestration (`ADR-0030`,
//! `ref[dsp.ctrl.dispatch.modulation-laws]`).
//!
//! Strictly `#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`.

#![forbid(unsafe_code)]

use dnam_kernels::{
    KernelVec4, MAX_PARALRU_R_F32, SONA_V5_CELLS_PER_STRIP, SONA_V5_FEATURES_PER_STRIP,
    SONA_V5_L4_READOUT_OFFSET, SONA_V5_L5_READOUT_OFFSET, StripParamsV5,
};

use crate::bin::{AFARS_Z_HEAD_DIM, AfarsTargetKind, StripDParam};
use crate::control::bus::laws::{eval_highway_intertier_gain_mod, eval_highway_vt_return_mod};
use crate::math::{MathBackend, SimdVec4, clamp_finite_f32, exp2_clamped24_f32, rcp_nr6_f64};

use super::super::super::AtomicStripParamsHot;
use super::super::{
    StripColdMeta, apply_post_s3_b_modal_to_w_ro, is_w_ro_stereo_identical,
    reset_strip_hot_to_bases,
};
use super::{
    apply_strip_d_target_cached, apply_strip_l_target_cached, apply_strip_s_target_cached,
};

const W_RO_VEC4_CHUNKS: usize = SONA_V5_FEATURES_PER_STRIP / 4;
const L4_CHUNK_START: usize = SONA_V5_L4_READOUT_OFFSET / 4;
const L5_CHUNK_START: usize = SONA_V5_L5_READOUT_OFFSET / 4;
const _: () = assert!(SONA_V5_FEATURES_PER_STRIP == W_RO_VEC4_CHUNKS * 4);
const _: () = assert!(SONA_V5_L4_READOUT_OFFSET == L4_CHUNK_START * 4);
const _: () = assert!(SONA_V5_L5_READOUT_OFFSET == L5_CHUNK_START * 4);
const _: () = assert!(L4_CHUNK_START < L5_CHUNK_START && L5_CHUNK_START < W_RO_VEC4_CHUNKS);

#[inline(always)]
fn retime_d_pole_0fdiv(base_rate: f32, base_pole: f32, oct: f32, inv_f_s_core_f32: f32) -> f32 {
    let clamped_oct = clamp_finite_f32(oct, -6.0, 6.0, 0.0);
    if clamped_oct == 0.0 {
        base_pole
    } else if base_rate <= 0.0 {
        0.0
    } else {
        let arg = (-core::f32::consts::LOG2_E
            * base_rate
            * inv_f_s_core_f32
            * exp2_clamped24_f32(-clamped_oct))
        .clamp(-24.0, 0.0);
        exp2_clamped24_f32(arg).clamp(0.0, MAX_PARALRU_R_F32)
    }
}

/// Independently retimes one `(cell, lane)` `D_0..D_3` asymmetric `ParaLRU` ZOH pole pair
/// `(alpha_rel, alpha_atk) -> (alpha_rel, delta_alpha = max(alpha_rel - alpha_atk, 0.0))` at
/// `3 kHz` with `0 FDIV` and `0 libm`, preserving exact `0-ULP` legacy symmetry when either base
/// rate is zero.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_strip_d_tau_cached<B: MathBackend>(
    hot: &mut AtomicStripParamsHot,
    decoded: &mut StripParamsV5<B::Vec4>,
    cold: &mut StripColdMeta,
    cell: usize,
    lane: usize,
    atk_oct: f32,
    rel_oct: f32,
    inv_f_s_core_f32: f32,
) {
    if cell >= SONA_V5_CELLS_PER_STRIP || lane >= 4 {
        return;
    }
    let base_rel = cold.base_d_tau_rel_inv_hz[cell][lane];
    let base_atk = cold.base_d_tau_atk_inv_hz[cell][lane];
    let (alpha_rel, delta_alpha) = if base_rel > 0.0 && base_atk > 0.0 {
        let a_rel = retime_d_pole_0fdiv(
            base_rel,
            cold.base_d_alpha[cell][lane],
            rel_oct,
            inv_f_s_core_f32,
        );
        let a_atk = retime_d_pole_0fdiv(
            base_atk,
            cold.base_d_alpha_atk[cell][lane],
            atk_oct,
            inv_f_s_core_f32,
        );
        (a_rel, (a_rel - a_atk).max(0.0))
    } else {
        let tau_oct = if base_rel > 0.0 {
            if rel_oct != 0.0 { rel_oct } else { atk_oct }
        } else {
            atk_oct
        };
        let a = retime_d_pole_0fdiv(
            cold.base_d_tau_inv_hz[cell][lane],
            cold.base_d_alpha[cell][lane],
            tau_oct,
            inv_f_s_core_f32,
        );
        (a, 0.0)
    };
    hot.d_alpha[cell][lane] = alpha_rel;
    cold.eff_d_delta_alpha[cell][lane] = delta_alpha;
    decoded.cells[cell].d.alpha = <B::Vec4 as KernelVec4>::load(&hot.d_alpha[cell]);
    decoded.cells[cell].d.delta_alpha =
        <B::Vec4 as KernelVec4>::load(&cold.eff_d_delta_alpha[cell]);
}

/// Applies exponential `log2_g_strip` (`2^{clamp(delta, -6, +4)}`) and Strip-Highway ingress scales.
#[inline]
pub fn apply_strip_gain_and_highway_cached<B: MathBackend>(
    hot: &mut AtomicStripParamsHot,
    decoded: &mut StripParamsV5<B::Vec4>,
    log2_g_strip: f32,
    hwy_oct: f32,
    vt_oct: f32,
) {
    let g_oct = clamp_finite_f32(log2_g_strip, -6.0, 4.0, 0.0);
    let gs = if g_oct == 0.0 {
        1.0
    } else {
        exp2_clamped24_f32(g_oct).clamp(0.0, 16.0)
    };
    hot.g_strip = gs;
    decoded.g_strip = gs;

    hot.g_hwy_scale = eval_highway_intertier_gain_mod(hwy_oct);
    hot.g_vt_scale = eval_highway_vt_return_mod(vt_oct);
    let hwy_s = <B::Vec4 as KernelVec4>::splat(hot.g_hwy_scale);
    let vt_s = <B::Vec4 as KernelVec4>::splat(hot.g_vt_scale);
    decoded.w_hwy_mid = KernelVec4::mul(B::fp16x4_to_vec4(&hot.w_hwy_mid_fp16), hwy_s);
    decoded.w_hwy_side = KernelVec4::mul(B::fp16x4_to_vec4(&hot.w_hwy_side_fp16), hwy_s);
    decoded.w_vt_mid = KernelVec4::mul(B::fp16x4_to_vec4(&hot.w_vt_mid_fp16), vt_s);
    decoded.w_vt_side = KernelVec4::mul(B::fp16x4_to_vec4(&hot.w_vt_side_fp16), vt_s);
}

/// Applies dense `SO(8)`-closed `z_head[0..8]` readout modulation onto `hot.w_ro_eff` and
/// `decoded.w_ro` via `7 x 4` contiguous hardware SIMD `fp16x4` FMA tiles (`0 FDIV`, `0 libm`).
#[inline]
pub fn apply_strip_z_head_cached<B: MathBackend>(
    hot: &mut AtomicStripParamsHot,
    decoded: &mut StripParamsV5<B::Vec4>,
    cold: &StripColdMeta,
    z_head: &[f32; AFARS_Z_HEAD_DIM],
) {
    let mut z_san = [0.0_f32; AFARS_Z_HEAD_DIM];
    let mut z_active_mask = 0_u8;
    for k in 0..AFARS_Z_HEAD_DIM {
        let zk = clamp_finite_f32(z_head[k], -64.0, 64.0, 0.0);
        z_san[k] = zk;
        if zk != 0.0 {
            z_active_mask |= 1_u8 << k;
        }
    }
    if z_active_mask == 0 {
        hot.w_ro_eff = cold.base_w_ro_lr;
        apply_post_s3_b_modal_to_w_ro(&mut hot.w_ro_eff, &cold.post_s3_b_modal);
    } else {
        let neg64 = <B::Vec4 as SimdVec4>::splat(-64.0);
        let pos64 = <B::Vec4 as SimdVec4>::splat(64.0);
        let b_modal_active = cold
            .post_s3_b_modal
            .iter()
            .any(|&b| b.to_bits() != 1.0_f32.to_bits());
        let bm_l4 = <B::Vec4 as SimdVec4>::load(&[
            cold.post_s3_b_modal[0],
            cold.post_s3_b_modal[1],
            cold.post_s3_b_modal[2],
            cold.post_s3_b_modal[3],
        ]);
        let bm_l5 = <B::Vec4 as SimdVec4>::load(&[
            cold.post_s3_b_modal[4],
            cold.post_s3_b_modal[5],
            cold.post_s3_b_modal[6],
            cold.post_s3_b_modal[7],
        ]);

        for ch in 0..2 {
            let base = &cold.base_w_ro_lr[ch];
            let mut acc = [
                <B::Vec4 as SimdVec4>::load(&[base[0], base[1], base[2], base[3]]),
                <B::Vec4 as SimdVec4>::load(&[base[4], base[5], base[6], base[7]]),
                <B::Vec4 as SimdVec4>::load(&[base[8], base[9], base[10], base[11]]),
                <B::Vec4 as SimdVec4>::load(&[base[12], base[13], base[14], base[15]]),
                <B::Vec4 as SimdVec4>::load(&[base[16], base[17], base[18], base[19]]),
                <B::Vec4 as SimdVec4>::load(&[base[20], base[21], base[22], base[23]]),
                <B::Vec4 as SimdVec4>::load(&[base[24], base[25], base[26], base[27]]),
            ];
            let mut rem = z_active_mask;
            while rem != 0 {
                let k = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let zkv = <B::Vec4 as SimdVec4>::splat(z_san[k]);
                let row = &cold.w_ro_head_fp16[k][ch];
                for c in 0..W_RO_VEC4_CHUNKS {
                    let o = c * 4;
                    let w = B::fp16x4_to_vec4(&[row[o], row[o + 1], row[o + 2], row[o + 3]]);
                    acc[c] = <B::Vec4 as SimdVec4>::fma(acc[c], w, zkv);
                }
            }
            for v in &mut acc {
                *v = <B::Vec4 as SimdVec4>::clamp(
                    <B::Vec4 as SimdVec4>::scrub_recursive_state(*v),
                    neg64,
                    pos64,
                );
            }
            if b_modal_active {
                for v in &mut acc[L4_CHUNK_START..L5_CHUNK_START] {
                    *v = <B::Vec4 as SimdVec4>::clamp(
                        <B::Vec4 as SimdVec4>::scrub_recursive_state(<B::Vec4 as SimdVec4>::mul(
                            *v, bm_l4,
                        )),
                        neg64,
                        pos64,
                    );
                }
                for v in &mut acc[L5_CHUNK_START..W_RO_VEC4_CHUNKS] {
                    *v = <B::Vec4 as SimdVec4>::clamp(
                        <B::Vec4 as SimdVec4>::scrub_recursive_state(<B::Vec4 as SimdVec4>::mul(
                            *v, bm_l5,
                        )),
                        neg64,
                        pos64,
                    );
                }
            }
            let dst = &mut hot.w_ro_eff[ch];
            for c in 0..W_RO_VEC4_CHUNKS {
                let a = <B::Vec4 as SimdVec4>::to_array(acc[c]);
                let o = c * 4;
                dst[o] = a[0];
                dst[o + 1] = a[1];
                dst[o + 2] = a[2];
                dst[o + 3] = a[3];
            }
        }
    }
    hot.mono_eligible = u8::from(cold.m_mono_eligible && is_w_ro_stereo_identical(&hot.w_ro_eff));
    decoded.w_ro = hot.w_ro_eff;
}

/// Convenience helper applying a slice of decoded `AFARS` target deltas and `z_head[0..8]` to a
/// single strip (`0 FDIV`, exact `DefaultOrigin` identity when deltas and `z_head` are `+0.0`).
#[inline]
pub fn apply_strip_ctrl_latch<B: MathBackend>(
    hot: &mut AtomicStripParamsHot,
    decoded: &mut StripParamsV5<B::Vec4>,
    cold: &mut StripColdMeta,
    strip_idx: usize,
    ctrl_frame: (&[Option<AfarsTargetKind>], &[f32], &[f32; AFARS_Z_HEAD_DIM]),
    f_s_core_hz: f64,
) {
    let (target_kinds, target_deltas, z_head) = ctrl_frame;
    let fs = if f_s_core_hz.is_finite() && f_s_core_hz >= 44_100.0 {
        f_s_core_hz
    } else {
        96_000.0
    };
    let inv_fs = rcp_nr6_f64(fs);
    let inv_fs_f32 = inv_fs as f32;
    reset_strip_hot_to_bases(hot, cold, fs, inv_fs);
    *decoded = hot.decode_to_kernel_params::<B>(cold);

    let mut log2_g = 0.0_f32;
    let mut hwy_oct = 0.0_f32;
    let mut vt_oct = 0.0_f32;
    let mut atk_oct = [[0.0_f32; 4]; SONA_V5_CELLS_PER_STRIP];
    let mut rel_oct = [[0.0_f32; 4]; SONA_V5_CELLS_PER_STRIP];
    let mut tau_dirty = [[false; 4]; SONA_V5_CELLS_PER_STRIP];

    let n = target_kinds.len().min(target_deltas.len());
    for slot in 0..n {
        let Some(kind) = target_kinds[slot] else {
            continue;
        };
        let d = target_deltas[slot];
        match kind {
            AfarsTargetKind::StripL {
                strip,
                stage,
                lane,
                param,
            } if usize::from(strip) == strip_idx => {
                let _ = apply_strip_l_target_cached::<B>(
                    hot,
                    decoded,
                    cold,
                    usize::from(stage),
                    usize::from(lane),
                    param,
                    d,
                    fs,
                    inv_fs,
                );
            }
            AfarsTargetKind::StripS {
                strip,
                cell,
                lane,
                param,
            } if usize::from(strip) == strip_idx => {
                apply_strip_s_target_cached::<B>(
                    hot,
                    decoded,
                    cold,
                    usize::from(cell),
                    usize::from(lane),
                    param,
                    d,
                );
            }
            AfarsTargetKind::StripD {
                strip,
                cell,
                lane,
                param,
            } if usize::from(strip) == strip_idx => {
                let c = usize::from(cell);
                let l = usize::from(lane);
                match param {
                    StripDParam::Log2TauAtk if c < SONA_V5_CELLS_PER_STRIP && l < 4 => {
                        atk_oct[c][l] = d;
                        tau_dirty[c][l] = true;
                    }
                    StripDParam::Log2TauRel if c < SONA_V5_CELLS_PER_STRIP && l < 4 => {
                        rel_oct[c][l] = d;
                        tau_dirty[c][l] = true;
                    }
                    _ => apply_strip_d_target_cached::<B>(hot, decoded, cold, c, l, param, d),
                }
            }
            AfarsTargetKind::StripLog2Gain { strip } if usize::from(strip) == strip_idx => {
                log2_g = d;
            }
            AfarsTargetKind::StripHighwayIntertier { strip } if usize::from(strip) == strip_idx => {
                hwy_oct += d;
            }
            AfarsTargetKind::GlobalHighwayIntertier => {
                hwy_oct += d;
            }
            AfarsTargetKind::StripHighwayVtReturn { strip } if usize::from(strip) == strip_idx => {
                vt_oct += d;
            }
            AfarsTargetKind::GlobalHighwayVtReturn => {
                vt_oct += d;
            }
            _ => {}
        }
    }
    for c in 0..SONA_V5_CELLS_PER_STRIP {
        for l in 0..4 {
            if tau_dirty[c][l] {
                apply_strip_d_tau_cached::<B>(
                    hot,
                    decoded,
                    cold,
                    c,
                    l,
                    atk_oct[c][l],
                    rel_oct[c][l],
                    inv_fs_f32,
                );
            }
        }
    }
    apply_strip_gain_and_highway_cached::<B>(hot, decoded, log2_g, hwy_oct, vt_oct);
    apply_strip_z_head_cached::<B>(hot, decoded, cold, z_head);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bin::SonaV5AtomicStripWire;
    use crate::graph::slab::strip_hot::hydrate_strip_from_wire;
    use crate::math::ScalarBackend;
    use zerocopy::byteorder::little_endian::F32;

    #[test]
    fn test_independent_log2_tau_atk_rel_retiming_preserves_zero_ulp_default() {
        let mut wire = SonaV5AtomicStripWire::identity();
        wire.stages_d[0].tau_atk_inv_hz = [F32::new(100.0); 4]; // 10 ms
        wire.stages_d[0].tau_rel_inv_hz = [F32::new(2.0); 4]; // 500 ms
        let (mut hot, mut cold) = hydrate_strip_from_wire(&wire, 96_000.0);
        let mut decoded = hot.decode_to_kernel_params::<ScalarBackend>(&cold);
        let inv_fs = rcp_nr6_f64(96_000.0) as f32;
        let base_a = hot.d_alpha[0][0];
        let base_da = cold.base_d_delta_alpha[0][0];
        assert!(base_da > 0.0);

        // Zero-octave retiming preserves exact 0-ULP base poles.
        apply_strip_d_tau_cached::<ScalarBackend>(
            &mut hot,
            &mut decoded,
            &mut cold,
            0,
            0,
            0.0,
            0.0,
            inv_fs,
        );
        assert_eq!(hot.d_alpha[0][0].to_bits(), base_a.to_bits());
        assert_eq!(cold.eff_d_delta_alpha[0][0].to_bits(), base_da.to_bits());

        // Faster attack (-2 oct -> 4x faster attack rate) keeps alpha_rel fixed while growing delta_alpha!
        apply_strip_d_tau_cached::<ScalarBackend>(
            &mut hot,
            &mut decoded,
            &mut cold,
            0,
            0,
            -2.0,
            0.0,
            inv_fs,
        );
        assert_eq!(hot.d_alpha[0][0].to_bits(), base_a.to_bits());
        assert!(cold.eff_d_delta_alpha[0][0] > base_da);
        assert_eq!(
            dnam_kernels::KernelVec4::to_array(decoded.cells[0].d.delta_alpha)[0],
            cold.eff_d_delta_alpha[0][0]
        );

        // Slower release (+2 oct) grows alpha_rel while keeping attack unchanged -> grows delta_alpha too!
        apply_strip_d_tau_cached::<ScalarBackend>(
            &mut hot,
            &mut decoded,
            &mut cold,
            0,
            0,
            0.0,
            2.0,
            inv_fs,
        );
        assert!(hot.d_alpha[0][0] > base_a);
        assert!(cold.eff_d_delta_alpha[0][0] > base_da);
    }
}
