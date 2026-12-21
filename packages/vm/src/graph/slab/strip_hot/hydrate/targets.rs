//! Per-target unaliased `AFARS` (`L_0..L_5`, `S_0..S_3`, `D_0..D_3`, `log2_g_strip`, Strip-Highway
//! ingress scales, and dense `SO(8)`-closed `W_ro_head[8][2][28]`) cached control latching
//! (`ADR-0030`, `ref[dsp.ctrl.dispatch.modulation-laws]`).
//!
//! Strictly `#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`.

#![forbid(unsafe_code)]

use dnam_kernels::{
    KernelVec4, MAX_DYN_D_B_DYN, MAX_DYN_D_BETA, MAX_DYN_D_W_P, MAX_LTV_OCT_WEIGHT,
    MAX_LTV_TPT_K_BASE, MAX_LTV_TPT_W_K, MAX_PARALRU_R_F32, MAX_SHAPE_S_DRIVE, MAX_SHAPE_S_G_EVEN,
    SONA_V5_CELLS_PER_STRIP, SONA_V5_FEATURES_PER_STRIP, SONA_V5_L4_READOUT_OFFSET,
    SONA_V5_L5_READOUT_OFFSET, SONA_V5_STAGES_L, StripParamsV5, UnifiedLogKneeVcaParamsVec4,
};

use crate::bin::{AFARS_Z_HEAD_DIM, AfarsTargetKind, StripDParam, StripLParam, StripSParam};
use crate::control::bus::laws::{eval_highway_intertier_gain_mod, eval_highway_vt_return_mod};
use crate::math::{
    MathBackend, SimdVec4, clamp_finite_f32, exp2_clamped24_f32, exp2_signed_oct_f32, f32_to_fp16,
    fp16_to_f32, rcp_nr6_f64,
};

use super::super::AtomicStripParamsHot;
use super::{
    StripColdMeta, apply_post_s3_b_modal_to_w_ro, is_w_ro_stereo_identical,
    prewarp_fc_at_core_rate, reset_strip_hot_to_bases,
};

const W_RO_VEC4_CHUNKS: usize = SONA_V5_FEATURES_PER_STRIP / 4;
const L4_CHUNK_START: usize = SONA_V5_L4_READOUT_OFFSET / 4;
const L5_CHUNK_START: usize = SONA_V5_L5_READOUT_OFFSET / 4;
const _: () = assert!(SONA_V5_FEATURES_PER_STRIP == W_RO_VEC4_CHUNKS * 4);
const _: () = assert!(SONA_V5_L4_READOUT_OFFSET == L4_CHUNK_START * 4);
const _: () = assert!(SONA_V5_L5_READOUT_OFFSET == L5_CHUNK_START * 4);
const _: () = assert!(L4_CHUNK_START < L5_CHUNK_START && L5_CHUNK_START < W_RO_VEC4_CHUNKS);

/// Applies one unaliased `StripL` target delta onto `hot`, `decoded`, and `cold.eff_l_log2_fc_hz`
/// (`0 FDIV`, `0 FSQRT`, `0 libm`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_strip_l_target_cached<B: MathBackend>(
    hot: &mut AtomicStripParamsHot,
    decoded: &mut StripParamsV5<B::Vec4>,
    cold: &mut StripColdMeta,
    stage: usize,
    lane: usize,
    param: StripLParam,
    delta: f32,
    f_s_core_hz: f64,
    inv_f_s_core: f64,
) -> bool {
    if stage >= SONA_V5_STAGES_L || lane >= 4 {
        return false;
    }
    let mut pole_dirty = false;
    match param {
        StripLParam::Log2Fc => {
            let g_oct = clamp_finite_f32(delta, -4.0, 4.0, 0.0);
            cold.eff_l_log2_fc_hz[stage][lane] = (cold.base_l_log2_fc_hz[stage][lane] + g_oct)
                .clamp(core::f32::consts::LOG2_10, 18.0);
            let fc_eff = if g_oct == 0.0 {
                cold.base_l_fc_hz[stage][lane]
            } else {
                cold.base_l_fc_hz[stage][lane] * exp2_signed_oct_f32(g_oct)
            };
            hot.l_g_host[stage][lane] = prewarp_fc_at_core_rate(fc_eff, f_s_core_hz, inv_f_s_core);
            let gv = <B::Vec4 as KernelVec4>::load(&hot.l_g_host[stage]);
            match stage {
                0..=3 => decoded.cells[stage].l.g_base = gv,
                4 => decoded.l4.g_base = gv,
                _ => decoded.l5.g_base = gv,
            }
            pole_dirty = true;
        }
        StripLParam::K => {
            let k_delta = clamp_finite_f32(delta, -MAX_LTV_TPT_K_BASE, MAX_LTV_TPT_K_BASE, 0.0);
            let k_eff = (cold.base_l_k[stage][lane] + k_delta).clamp(0.01, MAX_LTV_TPT_K_BASE);
            hot.l_k_fp16[stage][lane] = f32_to_fp16(k_eff);
            let kv = B::fp16x4_to_vec4(&hot.l_k_fp16[stage]);
            match stage {
                0..=3 => decoded.cells[stage].l.k_base = kv,
                4 => decoded.l4.k_base = kv,
                _ => decoded.l5.k_base = kv,
            }
            pole_dirty = true;
        }
        StripLParam::CLp | StripLParam::CBp | StripLParam::CU => {
            if stage < 5 {
                let tap = match param {
                    StripLParam::CLp => 0,
                    StripLParam::CBp => 1,
                    _ => 2,
                };
                let eff = (cold.base_l_tone[stage][tap][lane]
                    + clamp_finite_f32(delta, -16.0, 16.0, 0.0))
                .clamp(-16.0, 16.0);
                hot.l_tone_fp16[stage][tap][lane] = f32_to_fp16(eff);
                let tv = B::fp16x4_to_vec4(&hot.l_tone_fp16[stage][tap]);
                let dst = if stage < 4 {
                    &mut decoded.cells[stage].l_tone
                } else {
                    &mut decoded.l4_tone
                };
                match tap {
                    0 => dst.c_lp = tv,
                    1 => dst.c_bp = tv,
                    _ => dst.c_u = tv,
                }
            }
        }
        StripLParam::EnvWG => {
            if stage >= 1 {
                let eff = (cold.base_l_env_w_g[stage - 1][lane]
                    + clamp_finite_f32(delta, -MAX_LTV_OCT_WEIGHT, MAX_LTV_OCT_WEIGHT, 0.0))
                .clamp(-MAX_LTV_OCT_WEIGHT, MAX_LTV_OCT_WEIGHT);
                hot.l_env_w_g_fp16[stage - 1][lane] = f32_to_fp16(eff);
                let v = B::fp16x4_to_vec4(&hot.l_env_w_g_fp16[stage - 1]);
                match stage {
                    1..=3 => decoded.cells[stage].l.w_g = v,
                    4 => decoded.l4.w_g = v,
                    _ => decoded.l5.w_g = v,
                }
            }
        }
        StripLParam::EnvWK => {
            if stage >= 1 {
                let eff = (cold.base_l_env_w_k[stage - 1][lane]
                    + clamp_finite_f32(delta, -MAX_LTV_TPT_W_K, MAX_LTV_TPT_W_K, 0.0))
                .clamp(0.0, MAX_LTV_TPT_W_K);
                hot.l_env_w_k_fp16[stage - 1][lane] = f32_to_fp16(eff);
                let v = B::fp16x4_to_vec4(&hot.l_env_w_k_fp16[stage - 1]);
                match stage {
                    1..=3 => decoded.cells[stage].l.w_k = v,
                    4 => decoded.l4.w_k = v,
                    _ => decoded.l5.w_k = v,
                }
            }
        }
        StripLParam::PWG => {
            let eff = (cold.base_l_p_w_g[stage][lane]
                + clamp_finite_f32(delta, -MAX_LTV_OCT_WEIGHT, MAX_LTV_OCT_WEIGHT, 0.0))
            .clamp(-MAX_LTV_OCT_WEIGHT, MAX_LTV_OCT_WEIGHT);
            hot.l_p_w_g_fp16[stage][lane] = f32_to_fp16(eff);
            let v = B::fp16x4_to_vec4(&hot.l_p_w_g_fp16[stage]);
            match stage {
                0..=3 => decoded.cells[stage].l.w_p = v,
                4 => decoded.l4.w_p = v,
                _ => decoded.l5.w_p = v,
            }
        }
    }
    pole_dirty
}

/// Applies one unaliased `StripS` target delta onto `hot` and `decoded` (`0 FDIV`, `0 libm`).
#[inline]
pub fn apply_strip_s_target_cached<B: MathBackend>(
    hot: &mut AtomicStripParamsHot,
    decoded: &mut StripParamsV5<B::Vec4>,
    cold: &StripColdMeta,
    cell: usize,
    lane: usize,
    param: StripSParam,
    delta: f32,
) {
    if cell >= SONA_V5_CELLS_PER_STRIP || lane >= 4 {
        return;
    }
    match param {
        StripSParam::Log2Drive => {
            let drv_oct = clamp_finite_f32(delta, -3.0, 3.0, 0.0);
            let drv_eff = if drv_oct == 0.0 {
                cold.base_s_drive[cell][lane]
            } else {
                (cold.base_s_drive[cell][lane] * exp2_signed_oct_f32(drv_oct))
                    .clamp(0.0, MAX_SHAPE_S_DRIVE)
            };
            hot.s_drive_fp16[cell][lane] = f32_to_fp16(drv_eff);
            decoded.cells[cell].s.drive = B::fp16x4_to_vec4(&hot.s_drive_fp16[cell]);
        }
        StripSParam::GEven => {
            let eff = (cold.base_s_g_even[cell][lane] + clamp_finite_f32(delta, -4.0, 4.0, 0.0))
                .clamp(-MAX_SHAPE_S_G_EVEN, MAX_SHAPE_S_G_EVEN);
            hot.s_g_even_fp16[cell][lane] = f32_to_fp16(eff);
            decoded.cells[cell].s.g_even = B::fp16x4_to_vec4(&hot.s_g_even_fp16[cell]);
        }
        StripSParam::WfMix => {
            let eff = (cold.base_s_wf_mix[cell][lane] + clamp_finite_f32(delta, -1.0, 1.0, 0.0))
                .clamp(0.0, 1.0);
            hot.s_wf_mix_fp16[cell][lane] = f32_to_fp16(eff);
            decoded.cells[cell].s.wf_mix = B::fp16x4_to_vec4(&hot.s_wf_mix_fp16[cell]);
        }
        StripSParam::LinMix => {
            let eff = (cold.base_s_lin_mix[cell][lane] + clamp_finite_f32(delta, -1.0, 1.0, 0.0))
                .clamp(0.0, 1.0);
            hot.s_lin_mix_fp16[cell][lane] = f32_to_fp16(eff);
            let all_lin = hot.s_lin_mix_fp16[cell]
                .iter()
                .all(|&b| fp16_to_f32(b) >= 1.0);
            if all_lin {
                hot.lin_bypass_mask |= 1 << cell;
            } else {
                hot.lin_bypass_mask &= !(1 << cell);
            }
            decoded.cells[cell].s.lin_mix = B::fp16x4_to_vec4(&hot.s_lin_mix_fp16[cell]);
        }
    }
}

/// Applies one non-ballistic `StripD` target delta onto `hot`, `decoded`, and `cold.cells_vca_1_to_3`.
#[inline]
pub fn apply_strip_d_target_cached<B: MathBackend>(
    hot: &mut AtomicStripParamsHot,
    decoded: &mut StripParamsV5<B::Vec4>,
    cold: &mut StripColdMeta,
    cell: usize,
    lane: usize,
    param: StripDParam,
    delta: f32,
) {
    if cell >= SONA_V5_CELLS_PER_STRIP || lane >= 4 {
        return;
    }
    match param {
        StripDParam::BDyn => {
            let eff = (cold.base_d_b_dyn[cell][lane]
                + clamp_finite_f32(delta, -MAX_DYN_D_B_DYN, MAX_DYN_D_B_DYN, 0.0))
            .clamp(-MAX_DYN_D_B_DYN, MAX_DYN_D_B_DYN);
            hot.d_b_dyn_fp16[cell][lane] = f32_to_fp16(eff);
            decoded.cells[cell].d.b_dyn = B::fp16x4_to_vec4(&hot.d_b_dyn_fp16[cell]);
        }
        StripDParam::BetaSigned => {
            let eff = (cold.base_d_beta_signed[cell][lane]
                + clamp_finite_f32(delta, -MAX_DYN_D_BETA, MAX_DYN_D_BETA, 0.0))
            .clamp(-MAX_DYN_D_BETA, MAX_DYN_D_BETA);
            hot.d_beta_signed_fp16[cell][lane] = f32_to_fp16(eff);
            decoded.cells[cell].d.beta_signed = B::fp16x4_to_vec4(&hot.d_beta_signed_fp16[cell]);
        }
        StripDParam::BetaRect => {
            let eff = (cold.base_d_beta_rect[cell][lane]
                + clamp_finite_f32(delta, -MAX_DYN_D_BETA, MAX_DYN_D_BETA, 0.0))
            .clamp(0.0, MAX_DYN_D_BETA);
            hot.d_beta_rect_fp16[cell][lane] = f32_to_fp16(eff);
            decoded.cells[cell].d.beta_rect = B::fp16x4_to_vec4(&hot.d_beta_rect_fp16[cell]);
        }
        StripDParam::StereoLink => {
            let eff = (cold.base_d_stereo_link[cell][lane]
                + clamp_finite_f32(delta, -1.0, 1.0, 0.0))
            .clamp(0.0, 1.0);
            hot.d_stereo_link_fp16[cell][lane] = f32_to_fp16(eff);
            decoded.cells[cell].d.stereo_link = B::fp16x4_to_vec4(&hot.d_stereo_link_fp16[cell]);
        }
        StripDParam::WP => {
            let eff = (cold.base_d_w_p[cell][lane]
                + clamp_finite_f32(delta, -MAX_DYN_D_W_P, MAX_DYN_D_W_P, 0.0))
            .clamp(-MAX_DYN_D_W_P, MAX_DYN_D_W_P);
            hot.d_w_p_fp16[cell][lane] = f32_to_fp16(eff);
            decoded.cells[cell].d.w_p = B::fp16x4_to_vec4(&hot.d_w_p_fp16[cell]);
        }
        StripDParam::VcaThreshold | StripDParam::VcaSlope | StripDParam::VcaBMakeup => {
            let (p_idx, lo, hi) = match param {
                StripDParam::VcaThreshold => (0_usize, 0.0_f32, 16.0_f32),
                StripDParam::VcaSlope => (3_usize, -16.0_f32, 16.0_f32),
                _ => (4_usize, -16.0_f32, 16.0_f32),
            };
            let base_v = fp16_to_f32(cold.base_d_vca_fp16[cell][p_idx][lane]);
            let eff = (base_v + clamp_finite_f32(delta, -16.0, 16.0, 0.0)).clamp(lo, hi);
            let bits = f32_to_fp16(eff);
            let vca_pack = if cell == 0 {
                hot.d0_vca_inline_fp16[p_idx][lane] = bits;
                hot.d0_vca_inline_fp16
            } else {
                cold.cells_vca_1_to_3[cell - 1][p_idx][lane] = bits;
                cold.cells_vca_1_to_3[cell - 1]
            };
            let active = (0..4)
                .any(|l| fp16_to_f32(vca_pack[3][l]) != 0.0 || fp16_to_f32(vca_pack[4][l]) != 0.0);
            if active {
                hot.vca_active_mask |= 1 << cell;
                decoded.cells[cell].d.vca = UnifiedLogKneeVcaParamsVec4 {
                    theta_lin: B::fp16x4_to_vec4(&vca_pack[0]),
                    c_knee: B::fp16x4_to_vec4(&vca_pack[1]),
                    l_scale: B::fp16x4_to_vec4(&vca_pack[2]),
                    slope: B::fp16x4_to_vec4(&vca_pack[3]),
                    b_makeup: B::fp16x4_to_vec4(&vca_pack[4]),
                };
            } else {
                hot.vca_active_mask &= !(1 << cell);
                decoded.cells[cell].d.vca = UnifiedLogKneeVcaParamsVec4::idle();
            }
        }
        StripDParam::Log2TauAtk | StripDParam::Log2TauRel => {}
    }
}

/// Retimes one `(cell, lane)` `D_0..D_3` ZOH ballistic pole at `3 kHz` with `0 FDIV` and `0 libm`
/// via `exp2_clamped24_f32((-LOG2_E * base_tau_inv_hz * inv_fs_core * exp2(-tau_oct)).clamp(-24, 0))`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_strip_d_tau_cached<B: MathBackend>(
    hot: &mut AtomicStripParamsHot,
    decoded: &mut StripParamsV5<B::Vec4>,
    cold: &StripColdMeta,
    cell: usize,
    lane: usize,
    atk_oct: f32,
    rel_oct: f32,
    inv_f_s_core_f32: f32,
) {
    if cell >= SONA_V5_CELLS_PER_STRIP || lane >= 4 {
        return;
    }
    let tau_oct = if cold.base_d_tau_rel_inv_hz[cell][lane] > 0.0 {
        if rel_oct != 0.0 { rel_oct } else { atk_oct }
    } else {
        atk_oct
    };
    let clamped_oct = clamp_finite_f32(tau_oct, -6.0, 6.0, 0.0);
    let alpha = if clamped_oct == 0.0 {
        cold.base_d_alpha[cell][lane]
    } else {
        let base_rate = cold.base_d_tau_inv_hz[cell][lane];
        if base_rate <= 0.0 {
            0.0
        } else {
            let arg = (-core::f32::consts::LOG2_E
                * base_rate
                * inv_f_s_core_f32
                * exp2_clamped24_f32(-clamped_oct))
            .clamp(-24.0, 0.0);
            exp2_clamped24_f32(arg).clamp(0.0, MAX_PARALRU_R_F32)
        }
    };
    hot.d_alpha[cell][lane] = alpha;
    decoded.cells[cell].d.alpha = <B::Vec4 as KernelVec4>::load(&hot.d_alpha[cell]);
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
    use zerocopy::byteorder::little_endian::{F32, U16};

    use super::*;
    use crate::bin::SonaV5AtomicStripWire;
    use crate::graph::slab::strip_hot::hydrate_strip_from_wire;
    use crate::math::{ScalarBackend, ScalarVec4};

    struct StripLatchRig {
        hot: AtomicStripParamsHot,
        cold: StripColdMeta,
        decoded: StripParamsV5<ScalarVec4>,
        inv_fs: f64,
    }

    impl StripLatchRig {
        fn l(&mut self, stage: usize, lane: usize, p: StripLParam, d: f32) -> bool {
            apply_strip_l_target_cached::<ScalarBackend>(
                &mut self.hot,
                &mut self.decoded,
                &mut self.cold,
                stage,
                lane,
                p,
                d,
                96_000.0,
                self.inv_fs,
            )
        }
        fn s(&mut self, cell: usize, lane: usize, p: StripSParam, d: f32) {
            apply_strip_s_target_cached::<ScalarBackend>(
                &mut self.hot,
                &mut self.decoded,
                &self.cold,
                cell,
                lane,
                p,
                d,
            );
        }
        fn d(&mut self, cell: usize, lane: usize, p: StripDParam, d: f32) {
            apply_strip_d_target_cached::<ScalarBackend>(
                &mut self.hot,
                &mut self.decoded,
                &mut self.cold,
                cell,
                lane,
                p,
                d,
            );
        }
        fn tau(&mut self, cell: usize, atk: f32, rel: f32) -> f32 {
            apply_strip_d_tau_cached::<ScalarBackend>(
                &mut self.hot,
                &mut self.decoded,
                &self.cold,
                cell,
                0,
                atk,
                rel,
                self.inv_fs as f32,
            );
            if cell < SONA_V5_CELLS_PER_STRIP {
                self.hot.d_alpha[cell][0]
            } else {
                0.0
            }
        }
    }

    #[test]
    fn test_all_strip_afars_target_kinds_and_ctrl_latch_variants() {
        let mut wire = SonaV5AtomicStripWire::identity();
        wire.w_in_mid_fp16 = [U16::new(f32_to_fp16(0.5)); 4];
        wire.w_hwy_mid_fp16 = [U16::new(f32_to_fp16(0.25)); 4];
        wire.w_vt_mid_fp16 = [U16::new(f32_to_fp16(0.125)); 4];
        for s in 0..SONA_V5_STAGES_L {
            wire.stages_l[s].log2_fc_hz = [F32::new(9.5); 4];
            wire.stages_l[s].k_fp16 = [U16::new(f32_to_fp16(0.7)); 4];
        }
        for c in 0..SONA_V5_CELLS_PER_STRIP {
            wire.stages_d[c].tau_atk_inv_hz = [F32::new(200.0); 4];
            wire.stages_d[c].tau_rel_inv_hz = [F32::new(if c == 0 { 40.0 } else { 0.0 }); 4];
            wire.stages_s[c].drive_fp16 = [U16::new(f32_to_fp16(1.5)); 4];
            wire.stages_s[c].lin_mix_fp16 = [U16::new(f32_to_fp16(0.5)); 4];
        }
        wire.post_s3_b_modal_f32 = [F32::new(0.5); 8];
        wire.w_ro_lr_f32[0][8] = F32::new(0.4);
        wire.w_ro_lr_f32[1][8] = F32::new(0.4);
        wire.w_ro_lr_f32[0][16] = F32::new(0.6);
        wire.w_ro_lr_f32[1][16] = F32::new(0.6);
        wire.w_ro_head_fp16[0][0][8] = U16::new(f32_to_fp16(0.2));
        wire.w_ro_head_fp16[0][1][8] = U16::new(f32_to_fp16(0.2));
        wire.w_ro_head_fp16[1][0][16] = U16::new(f32_to_fp16(0.3));
        wire.w_ro_head_fp16[1][1][16] = U16::new(f32_to_fp16(0.3));

        let (hot, cold) = hydrate_strip_from_wire(&wire, 96_000.0);
        let decoded = hot.decode_to_kernel_params::<ScalarBackend>(&cold);
        let mut rig = StripLatchRig {
            hot,
            cold,
            decoded,
            inv_fs: rcp_nr6_f64(96_000.0),
        };

        // Out-of-bounds guards return cleanly.
        assert!(!rig.l(6, 0, StripLParam::Log2Fc, 0.5));
        rig.s(4, 0, StripSParam::Log2Drive, 0.5);
        rig.d(4, 0, StripDParam::BDyn, 0.1);
        assert_eq!(rig.tau(4, 0.1, 0.1), 0.0);

        // Exercise every StripLParam across stages 0, 1, 4, 5 (including zero-delta Log2Fc).
        for stage in [0_usize, 1, 4, 5] {
            for &param in &[
                StripLParam::Log2Fc,
                StripLParam::K,
                StripLParam::CLp,
                StripLParam::CBp,
                StripLParam::CU,
                StripLParam::EnvWG,
                StripLParam::EnvWK,
                StripLParam::PWG,
            ] {
                let dirty = rig.l(stage, 0, param, 0.25);
                assert_eq!(dirty, matches!(param, StripLParam::Log2Fc | StripLParam::K));
            }
        }
        assert!(rig.l(0, 0, StripLParam::Log2Fc, 0.0));

        // Exercise every StripSParam including LinMix bypass toggle on/off and zero Log2Drive.
        for &(param, d) in &[
            (StripSParam::Log2Drive, 0.2),
            (StripSParam::Log2Drive, 0.0),
            (StripSParam::GEven, 0.2),
            (StripSParam::WfMix, 0.2),
            (StripSParam::LinMix, 0.2),
        ] {
            rig.s(0, 0, param, d);
        }
        for lane in 0..4 {
            rig.s(0, lane, StripSParam::LinMix, 1.0);
        }
        assert_ne!(rig.hot.lin_bypass_mask & 1, 0);
        rig.s(0, 0, StripSParam::LinMix, -0.5);
        assert_eq!(rig.hot.lin_bypass_mask & 1, 0);

        // Exercise every StripDParam across cells 0 and 1 (VCA active -> idle transitions + tau).
        for cell in [0_usize, 1] {
            for &param in &[
                StripDParam::BDyn,
                StripDParam::BetaSigned,
                StripDParam::BetaRect,
                StripDParam::StereoLink,
                StripDParam::WP,
                StripDParam::VcaThreshold,
                StripDParam::VcaSlope,
                StripDParam::VcaBMakeup,
                StripDParam::Log2TauAtk,
                StripDParam::Log2TauRel,
            ] {
                rig.d(cell, 0, param, 0.25);
            }
            assert_ne!(rig.hot.vca_active_mask & (1 << cell), 0);
            for &p in &[StripDParam::VcaSlope, StripDParam::VcaBMakeup] {
                rig.d(cell, 0, p, 0.0);
            }
            assert_eq!(rig.hot.vca_active_mask & (1 << cell), 0);
        }

        // Exercise tau ZOH branches + full ±6.0 oct retiming (`target_id/decode.rs` `(-6.0, 6.0)`).
        rig.cold.base_d_tau_inv_hz[2][0] = 0.0;
        for &(cell, atk, rel) in &[(0, 0.5, 0.0), (1, 0.5, 0.0), (0, 0.0, 0.0), (2, 0.5, 0.5)] {
            rig.tau(cell, atk, rel);
        }
        assert_eq!(rig.hot.d_alpha[2][0], 0.0);
        assert!(rig.tau(0, -6.0, -6.0) < rig.tau(0, -4.0, -4.0));
        assert!(rig.tau(0, 6.0, 6.0) > rig.tau(0, 4.0, 4.0));

        // Full-range StripLParam::K (-1.9, +3.5 from k_base=2.0) and StripSParam::GEven (+0.8 -> -0.8).
        rig.cold.base_l_k[0][0] = 2.0;
        rig.l(0, 0, StripLParam::K, -1.9);
        assert!((fp16_to_f32(rig.hot.l_k_fp16[0][0]) - 0.1).abs() < 1.0e-3);
        rig.l(0, 0, StripLParam::K, 3.5);
        assert!((fp16_to_f32(rig.hot.l_k_fp16[0][0]) - 5.5).abs() < 1.0e-2);
        rig.cold.base_s_g_even[0][0] = 0.8;
        rig.s(0, 0, StripSParam::GEven, -1.6);
        assert!((fp16_to_f32(rig.hot.s_g_even_fp16[0][0]) + 0.8).abs() < 2.0e-3);

        // Exercise apply_strip_ctrl_latch with every strip/highway target variant + fallback fs + z_head.
        let kinds = [
            None,
            Some(AfarsTargetKind::StripL {
                strip: 0,
                stage: 1,
                lane: 1,
                param: StripLParam::K,
            }),
            Some(AfarsTargetKind::StripS {
                strip: 0,
                cell: 1,
                lane: 1,
                param: StripSParam::GEven,
            }),
            Some(AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 1,
                param: StripDParam::Log2TauAtk,
            }),
            Some(AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 1,
                param: StripDParam::Log2TauRel,
            }),
            Some(AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 1,
                param: StripDParam::BDyn,
            }),
            Some(AfarsTargetKind::StripLog2Gain { strip: 0 }),
            Some(AfarsTargetKind::StripHighwayIntertier { strip: 0 }),
            Some(AfarsTargetKind::GlobalHighwayIntertier),
            Some(AfarsTargetKind::StripHighwayVtReturn { strip: 0 }),
            Some(AfarsTargetKind::GlobalHighwayVtReturn),
            Some(AfarsTargetKind::StripLog2Gain { strip: 1 }),
        ];
        let deltas = [
            0.0_f32, 0.2, 0.1, 0.5, 0.5, 0.15, 0.5, 0.25, 0.25, -0.25, -0.25, 0.5,
        ];
        let mut z_hd = [0.0_f32; AFARS_Z_HEAD_DIM];
        z_hd[0] = 1.0;
        z_hd[1] = 0.5;
        apply_strip_ctrl_latch::<ScalarBackend>(
            &mut rig.hot,
            &mut rig.decoded,
            &mut rig.cold,
            0,
            (&kinds, &deltas, &z_hd),
            0.0,
        );
        // Post-S_3 b_modal = 0.5 scales both L4 (feat 8: (0.4 + 0.2) * 0.5 = 0.3) and L5 (feat 16: (0.6 + 0.15) * 0.5 = 0.375).
        assert!((rig.hot.w_ro_eff[0][8] - 0.3).abs() < 1.0e-4);
        assert!((rig.hot.w_ro_eff[0][16] - 0.375).abs() < 1.0e-4);
        assert_eq!(rig.decoded.w_ro, rig.hot.w_ro_eff);
    }
}
