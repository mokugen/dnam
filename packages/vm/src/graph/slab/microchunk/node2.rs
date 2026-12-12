//! `SONA v5.0` `Node 2` two-step causal acoustic cascade & `WDW` partition:
//! - Step 1: `s_cab = (I + T_dense[32..128] + L_modal[8..32 AP-SVF]) * s_core + G_di * u_1x[n - PDC]`
//! - Step 2: `y_out = tank_dry_mix * s_cab + (T_sparse_ER[8..32] + T_sparse_Mod[1..4] + Q_post_delta) * s_cab`
//!
//! Strictly `#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`.

#![forbid(unsafe_code)]

use dnam_kernels::{ER_SPARSE_RING_MASK, canonicalize_zero_f32_bits, scrub_and_flush_f32_bits};

use crate::graph::GraphBackend;
use crate::graph::t_dense::{
    T_DENSE_RING_MASK, eval_t_dense_slice_mono, eval_t_dense_slice_stereo,
};
use crate::graph::transport::{
    INV_ACTIVE_QUADS, QuadTopRead, TRANSPORT_MAX_QUADS, resolve_quad_ring,
};
use crate::math::{fp16_to_f32, saturation_flags};
use crate::types::VmError;

use super::super::layout::{SonaHotSlab, U1X_PDC_RING_MASK};
use super::telemetry::BlockTelemetry;

/// Evaluates Step 1 of `Node 2` (`s_cab = (I + T_dense + L_modal) * s_core + G_di * u_1x[n - PDC]`)
/// for one host frame, updating the single shared `s_core_ring` and `s_cab_ring` (`0` duplicate
/// `conv_ring`, `0-ULP` stereo/mono parity).
#[inline]
pub(super) fn step_node2_s_cab<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    s_core: [f32; 2],
    u_1x_in: [f32; 2],
    mono_fast: bool,
) -> [f32; 2] {
    let use_cold_fir = slab.cold_fir_ext();
    let active_banks = slab.cold().active_l_modal_banks;
    let g_di = slab.lite.g_di_lr;

    // 1. Write u_1x[n] and read PDC-aligned u_1x[n - PDC].
    let u_pdc = {
        let cold = slab.cold_mut();
        let pos = cold.u_1x_ring_pos;
        cold.u_1x_ring_l[pos] = u_1x_in[0];
        cold.u_1x_ring_r[pos] = if mono_fast { u_1x_in[0] } else { u_1x_in[1] };
        let pdc = cold.zoh.os_latency_samples;
        let read_idx = pos.wrapping_sub(pdc) & U1X_PDC_RING_MASK;
        let out = [cold.u_1x_ring_l[read_idx], cold.u_1x_ring_r[read_idx]];
        cold.u_1x_ring_pos = (pos + 1) & U1X_PDC_RING_MASK;
        out
    };

    // 2. Evaluate `T_dense` monic early FIR (`k >= 1` at 48 kHz; `ConvolverHighSrFirExt` off-48 kHz).
    let t_dense = if use_cold_fir {
        let ((el, er), _) = slab
            .cold_mut()
            .convolver_fir_ext
            .step_frame(s_core[0], if mono_fast { s_core[0] } else { s_core[1] });
        if mono_fast { [el, el] } else { [el, er] }
    } else {
        let write_pos = slab.cold().s_core_ring_pos;
        let cold = slab.cold();
        if mono_fast {
            let mut acc = eval_t_dense_slice_mono(
                &slab.lite.t_dense_l_lite_fp16,
                &cold.s_core_ring_l,
                write_pos,
                1,
            );
            if active_banks >= 2 {
                acc += eval_t_dense_slice_mono(
                    &slab.full_delta.t_dense_l_full_fp16,
                    &cold.s_core_ring_l,
                    write_pos,
                    33,
                );
            }
            if active_banks >= 3 {
                acc += eval_t_dense_slice_mono(
                    &slab.pro_delta.t_dense_l_pro_fp16,
                    &cold.s_core_ring_l,
                    write_pos,
                    49,
                );
            }
            if active_banks >= 4 {
                acc += eval_t_dense_slice_mono(
                    &slab.ultra_delta.t_dense_l_ultra_fp16,
                    &cold.s_core_ring_l,
                    write_pos,
                    97,
                );
            }
            [acc, acc]
        } else {
            let mut acc = eval_t_dense_slice_stereo(
                &slab.lite.t_dense_l_lite_fp16,
                &slab.lite.t_dense_r_lite_fp16,
                &cold.s_core_ring_l,
                &cold.s_core_ring_r,
                write_pos,
                1,
            );
            if active_banks >= 2 {
                let d = eval_t_dense_slice_stereo(
                    &slab.full_delta.t_dense_l_full_fp16,
                    &slab.full_delta.t_dense_r_full_fp16,
                    &cold.s_core_ring_l,
                    &cold.s_core_ring_r,
                    write_pos,
                    33,
                );
                acc[0] += d[0];
                acc[1] += d[1];
            }
            if active_banks >= 3 {
                let d = eval_t_dense_slice_stereo(
                    &slab.pro_delta.t_dense_l_pro_fp16,
                    &slab.pro_delta.t_dense_r_pro_fp16,
                    &cold.s_core_ring_l,
                    &cold.s_core_ring_r,
                    write_pos,
                    49,
                );
                acc[0] += d[0];
                acc[1] += d[1];
            }
            if active_banks >= 4 {
                let d = eval_t_dense_slice_stereo(
                    &slab.ultra_delta.t_dense_l_ultra_fp16,
                    &slab.ultra_delta.t_dense_r_ultra_fp16,
                    &cold.s_core_ring_l,
                    &cold.s_core_ring_r,
                    write_pos,
                    97,
                );
                acc[0] += d[0];
                acc[1] += d[1];
            }
            acc
        }
    };

    // Push s_core into the single shared 128-frame history ring after causal k>=1 reads.
    {
        let cold = slab.cold_mut();
        let pos = cold.s_core_ring_pos;
        cold.s_core_ring_l[pos] = s_core[0];
        cold.s_core_ring_r[pos] = if mono_fast { s_core[0] } else { s_core[1] };
        cold.s_core_ring_pos = (pos + 1) & T_DENSE_RING_MASK;
    }

    // 3. Evaluate All-Pass-Chained `L_modal` (`1..4` `ApModalBank8` = `8..32` biquads).
    let l_modal = if mono_fast {
        let mut u_ap = s_core[0];
        let mut acc = 0.0_f32;
        let mut b = 0_usize;
        while b < active_banks {
            let (m_out, next_ap) = slab.l_modal_bank_mut(b).step_mono(u_ap);
            acc += m_out;
            u_ap = next_ap;
            b += 1;
        }
        [acc, acc]
    } else {
        let mut u_ap = s_core;
        let mut acc = [0.0_f32; 2];
        let mut b = 0_usize;
        while b < active_banks {
            let (m_out, next_ap) = slab.l_modal_bank_mut(b).step_stereo(u_ap);
            acc[0] += m_out[0];
            acc[1] += m_out[1];
            u_ap = next_ap;
            b += 1;
        }
        acc
    };

    let s_cab_l =
        canonicalize_zero_f32_bits(s_core[0] + t_dense[0] + l_modal[0] + g_di[0] * u_pdc[0]);
    let s_cab_r = if mono_fast {
        s_cab_l
    } else {
        canonicalize_zero_f32_bits(s_core[1] + t_dense[1] + l_modal[1] + g_di[1] * u_pdc[1])
    };
    [s_cab_l, s_cab_r]
}

/// Output of Step 2 of `Node 2` (`s_cab` + spatial wet delta for `last_wdw_partition()`).
pub(super) struct Node2PostOut {
    pub tank_lr: (f32, f32),
    pub core_lr: [f32; 2],
    pub wet_lr: [f32; 2],
}

/// Evaluates Step 2 of `Node 2` (`y_out = tank_dry_mix * s_cab + (T_sparse_ER + T_sparse_Mod +
/// Q_post_delta) * s_cab`) for one host frame, updating `s_cab_ring` and `TransportQuad` feedback.
#[inline]
pub(super) fn step_node2_post_and_transport_end<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    reads: &[QuadTopRead; TRANSPORT_MAX_QUADS],
    s_cab: [f32; 2],
    mono_fast: bool,
    tel: &mut BlockTelemetry,
) -> Result<Node2PostOut, VmError> {
    let active_banks = slab.cold().active_l_modal_banks;

    // 1. Write s_cab to shared 1,024-sample ring and evaluate `T_sparse_ER` (`1..4` banks).
    let cab_pos = {
        let cold = slab.cold_mut();
        let pos = cold.s_cab_ring_pos;
        cold.s_cab_ring_l[pos] = s_cab[0];
        cold.s_cab_ring_r[pos] = if mono_fast { s_cab[0] } else { s_cab[1] };
        cold.s_cab_ring_pos = (pos + 1) & ER_SPARSE_RING_MASK;
        pos
    };

    let mut er_acc = [0.0_f32; 2];
    {
        let banks = [
            slab.lite.er_sparse_lite,
            slab.full_delta.er_sparse_full,
            slab.pro_delta.er_sparse_pro,
            slab.ultra_delta.er_sparse_ultra,
        ];
        let cold = slab.cold_mut();
        let mut b = 0_usize;
        while b < active_banks {
            if mono_fast {
                let y = banks[b].step_mono(
                    &mut cold.er_damp[b],
                    &cold.s_cab_ring_l,
                    cab_pos,
                    ER_SPARSE_RING_MASK,
                );
                er_acc[0] += y;
                er_acc[1] += y;
            } else {
                let y = banks[b].step_stereo(
                    &mut cold.er_damp[b],
                    &cold.s_cab_ring_l,
                    &cold.s_cab_ring_r,
                    cab_pos,
                    ER_SPARSE_RING_MASK,
                );
                er_acc[0] += y[0];
                er_acc[1] += y[1];
            }
            b += 1;
        }
    }

    // 2. Evaluate `T_sparse_Mod` (`1..4` quads + Schroeder FDN + unitary freeze).
    let (sum_l, sum_r, wet_scale, sat) = {
        let cold = &mut slab.cold.as_mut_slice()[0];
        let active_q = cold.active_transport_quads.min(TRANSPORT_MAX_QUADS);
        let quad_refs = [
            &mut slab.lite.transport_quad0,
            &mut slab.full_delta.transport_quad1,
            &mut slab.pro_delta.transport_quad2,
            &mut slab.ultra_delta.transport_quad3,
        ];
        let mut y_wet = [(0.0_f32, 0.0_f32); TRANSPORT_MAX_QUADS];
        let (mut sum_l, mut sum_r) = (0.0_f32, 0.0_f32);
        for q in 0..active_q {
            let eff = &cold.transport_quad_eff[q];
            let (yl, yr) = quad_refs[q].finish_post_convolver_output::<B>(eff, &reads[q]);
            y_wet[q] = (yl, yr);
            sum_l += yl;
            sum_r += yr;
        }
        let inv_q = INV_ACTIVE_QUADS[active_q];
        let (mean_l, mean_r) = (sum_l * inv_q, sum_r * inv_q);
        let mut sat = false;
        for q in 0..active_q {
            let eff = &cold.transport_quad_eff[q];
            let (mut ser_l, mut ser_r) = (0.0_f32, 0.0_f32);
            if q > 0 {
                let row = &cold.transport_quad_meta[q].m_series_row;
                for (src, &y_s) in y_wet.iter().enumerate().take(q) {
                    let w = row[src];
                    ser_l += w * y_s.0;
                    ser_r += w * y_s.1;
                }
            }
            let x_q = (s_cab[0] + ser_l, s_cab[1] + ser_r);
            let s_sum = (eff.alpha_sum_fb * mean_l, eff.alpha_sum_fb * mean_r);
            let ring = resolve_quad_ring(
                q,
                quad_refs[q].flags,
                &mut slab.lite.transport0_ring,
                &mut cold.transport_ext,
            )?;
            sat |= quad_refs[q].step_end_of_frame_write::<B>(
                ring,
                eff,
                reads[q],
                x_q,
                s_sum,
                &mut cold.transport_quad_runtime[q],
            );
        }
        let ws = if active_q > 0 {
            cold.transport_quad_eff[0].wet_scale
        } else {
            1.0
        };
        (sum_l, sum_r, ws, sat)
    };
    if sat {
        tel.sat_flags |= saturation_flags::FP16_SATURATED;
    }

    // 3. Optional `Node 2` `Q_post_delta` (`0-ULP` bypassed when `q_node2_mix == 0`).
    let q_post_mix = fp16_to_f32(slab.lite.q_node2_mix_fp16);
    let q_delta = if q_post_mix > 0.0 {
        let hoisted = slab.cold().op_n_pre_hoisted;
        let q_out = slab
            .cold_mut()
            .pooled_q_post
            .step_blended_stereo(s_cab[0], s_cab[1], q_post_mix, &hoisted);
        [q_out[0] - s_cab[0], q_out[1] - s_cab[1]]
    } else {
        [0.0, 0.0]
    };

    let stage_dry_mix_eff = fp16_to_f32(slab.lite.tank_dry_mix_eff_fp16);
    let clean_l = scrub_and_flush_f32_bits(s_cab[0]);
    let clean_r = scrub_and_flush_f32_bits(s_cab[1]);
    let core_l = stage_dry_mix_eff * clean_l;
    let core_r = stage_dry_mix_eff * clean_r;
    let wet_l = er_acc[0] + wet_scale * sum_l + q_delta[0];
    let wet_r = er_acc[1] + wet_scale * sum_r + q_delta[1];
    let g_stereo_l = fp16_to_f32(slab.lite.slot31_lr_gain_fp16[0]);
    let g_stereo_r = fp16_to_f32(slab.lite.slot31_lr_gain_fp16[1]);
    Ok(Node2PostOut {
        tank_lr: (g_stereo_l * (core_l + wet_l), g_stereo_r * (core_r + wet_r)),
        core_lr: [g_stereo_l * core_l, g_stereo_r * core_r],
        wet_lr: [g_stereo_l * wet_l, g_stereo_r * wet_r],
    })
}
