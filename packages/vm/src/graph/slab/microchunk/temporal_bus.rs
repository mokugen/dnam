//! Unified `SONA v5.0` `1x` Temporal Delay Bus `T` (`[16, 32, 48, 64]` continuous-lag damped
//! reflections with `tau >= 1` host frame + `[1, 2, 3, 4]` modulated `TransportQuad`s +
//! `[0, 8, 12, 16]` Schroeder FDN + tier-causal `v_T <= t(s)` top-of-frame tap projection) and
//! direct output summation `y = y_strips + y_T + G_di * u_pdc` (+ optional post `PooledBusQ`
//! and `slot 31 L/R` stereo AM; `#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`,
//! `0 FDIV`/`FSQRT`/`IDIV`/`libm`, `ADR-0030`, `ref[dsp.op-t.routing.per-quad-and-series]`).

#![forbid(unsafe_code)]

use dnam_kernels::{canonicalize_zero_f32_bits, scrub_and_flush_f32_bits};

use crate::graph::GraphBackend;
use crate::graph::t_reflections::{
    T_REFL_EXT_RING_CAP, T_REFL_EXT_RING_MASK, T_REFL_INLINE_RING_CAP, T_REFL_INLINE_RING_MASK,
};
use crate::graph::transport::{
    INV_ACTIVE_QUADS, QuadTopRead, TRANSPORT_MAX_QUADS, resolve_quad_ring,
};
use crate::math::{fp16_to_f32, saturation_flags};
use crate::types::VmError;

use super::super::layout::{SonaHotSlab, TIER_UPSHIFT_RAMP_FRAMES, U1X_PDC_RING_MASK};
use super::core_runner::CoreFrameOut;
use super::telemetry::BlockTelemetry;

const INV_64: f32 = 1.0 / (TIER_UPSHIFT_RAMP_FRAMES as f32);

/// Evaluates tier-causal `1x` `v_T[0..4]` top-of-frame returns (`v_T[t]` sums strictly across
/// `Quad q <= t`, returning `[[0.0; 2]; 4]` in `0` MACs whenever `vt_tier_active_mask == 0`).
#[inline(always)]
pub(super) fn eval_tier_causal_vt_1x<B: GraphBackend>(
    slab: &SonaHotSlab<'_, B>,
    reads: &[QuadTopRead; TRANSPORT_MAX_QUADS],
) -> [[f32; 2]; 4] {
    let vt_mask = slab.lite.vt_tier_active_mask;
    if vt_mask == 0 {
        return [[0.0; 2]; 4];
    }
    let op_t_gain = fp16_to_f32(slab.lite.op_t_gain_fp16);
    if op_t_gain == 0.0 {
        return [[0.0; 2]; 4];
    }
    let max_vt_q = ((8 - vt_mask.leading_zeros()) as usize)
        .min(slab.cold().active_transport_quads)
        .min(TRANSPORT_MAX_QUADS);
    let mut out = [[0.0_f32; 2]; 4];
    let mut cum_l = 0.0_f32;
    let mut cum_r = 0.0_f32;
    for q in 0..max_vt_q {
        let base = q * 4;
        for l in 0..4 {
            let v = reads[q].cb_v_read[l];
            let [wl, wr] = slab.opt_to_lr_fp16(base + l);
            cum_l += v * fp16_to_f32(wl);
            cum_r += v * fp16_to_f32(wr);
        }
        out[q] = [
            canonicalize_zero_f32_bits(op_t_gain * cum_l),
            canonicalize_zero_f32_bits(op_t_gain * cum_r),
        ];
    }
    out
}

/// Evaluates tier-causal `1x` `v_T` across a `4`-frame micro-chunk (`0-ULP` parity with 4 calls
/// to [`eval_tier_causal_vt_1x`], `0` MACs when `vt_tier_active_mask == 0`).
#[inline(always)]
pub(super) fn eval_tier_causal_vt_1x_chunk4<B: GraphBackend>(
    slab: &SonaHotSlab<'_, B>,
    reads_4: &[[QuadTopRead; TRANSPORT_MAX_QUADS]; 4],
) -> [[[f32; 2]; 4]; 4] {
    let vt_mask = slab.lite.vt_tier_active_mask;
    if vt_mask == 0 {
        return [[[0.0; 2]; 4]; 4];
    }
    let op_t_gain = fp16_to_f32(slab.lite.op_t_gain_fp16);
    if op_t_gain == 0.0 {
        return [[[0.0; 2]; 4]; 4];
    }
    let max_vt_q = ((8 - vt_mask.leading_zeros()) as usize)
        .min(slab.cold().active_transport_quads)
        .min(TRANSPORT_MAX_QUADS);
    let mut wl = [[0.0_f32; 4]; TRANSPORT_MAX_QUADS];
    let mut wr = [[0.0_f32; 4]; TRANSPORT_MAX_QUADS];
    for q in 0..max_vt_q {
        let base = q * 4;
        let p0 = slab.opt_to_lr_fp16(base);
        let p1 = slab.opt_to_lr_fp16(base + 1);
        let p2 = slab.opt_to_lr_fp16(base + 2);
        let p3 = slab.opt_to_lr_fp16(base + 3);
        wl[q] = B::fp16x4_to_f32x4(&[p0[0], p1[0], p2[0], p3[0]]);
        wr[q] = B::fp16x4_to_f32x4(&[p0[1], p1[1], p2[1], p3[1]]);
    }
    let mut out = [[[0.0_f32; 2]; 4]; 4];
    for f in 0..4 {
        let mut cum_l = 0.0_f32;
        let mut cum_r = 0.0_f32;
        for q in 0..max_vt_q {
            let v = &reads_4[f][q].cb_v_read;
            for l in 0..4 {
                cum_l += v[l] * wl[q][l];
                cum_r += v[l] * wr[q][l];
            }
            out[f][q] = [
                canonicalize_zero_f32_bits(op_t_gain * cum_l),
                canonicalize_zero_f32_bits(op_t_gain * cum_r),
            ];
        }
    }
    out
}

/// Evaluates `4` consecutive host frames of `[16, 32, 48, 64]` `1x` `T` damped reflections via
/// `KernelVec4` Catmull-Rom gather whenever all active taps satisfy `max_d_int <= cap - 7`
/// (`0-ULP` identical to 4 sequential calls; returns `None` to fall back on extreme max lags).
#[inline]
pub(super) fn step_reflections_chunk4<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    core_4: &[CoreFrameOut; 4],
    mono_fast: bool,
) -> Option<[[f32; 2]; 4]> {
    let use_refl_ext = slab.refl_ext_ring_active();
    let cold = slab.cold_mut();
    let active_refl_banks = cold.active_refl_banks;
    let cap = if use_refl_ext {
        T_REFL_EXT_RING_CAP
    } else {
        T_REFL_INLINE_RING_CAP
    };
    let safe_max_d = cap - 7;
    for b in 0..active_refl_banks {
        let dec = &cold.refl_decoded[b];
        if dec.active_count != 0 && dec.max_d_int > safe_max_d {
            return None;
        }
    }
    let mut refl_4 = [[0.0_f32; 2]; 4];
    if use_refl_ext {
        let pos0 = cold.y_strips_ring_pos & T_REFL_EXT_RING_MASK;
        let (ring_l, ring_r) = cold
            .refl_ext_ring
            .as_mut_slice()
            .split_at_mut(T_REFL_EXT_RING_CAP);
        for (f, cf) in core_4.iter().enumerate() {
            let p = (pos0 + f) & T_REFL_EXT_RING_MASK;
            ring_l[p] = cf.y_strips[0];
            ring_r[p] = if mono_fast {
                cf.y_strips[0]
            } else {
                cf.y_strips[1]
            };
        }
        cold.y_strips_ring_pos = (pos0 + 4) & T_REFL_EXT_RING_MASK;
        for b in 0..active_refl_banks {
            let dec = &cold.refl_decoded[b];
            if dec.active_count == 0 {
                continue;
            }
            if mono_fast && dec.mono_symmetric {
                let y4 = dec.step_mono_chunk4::<B>(
                    &mut cold.refl_damp[b],
                    ring_l,
                    pos0,
                    T_REFL_EXT_RING_MASK,
                );
                for f in 0..4 {
                    refl_4[f][0] += y4[f];
                    refl_4[f][1] += y4[f];
                }
            } else {
                let y4 = dec.step_stereo_chunk4::<B>(
                    &mut cold.refl_damp[b],
                    ring_l,
                    ring_r,
                    pos0,
                    T_REFL_EXT_RING_MASK,
                );
                for f in 0..4 {
                    refl_4[f][0] += y4[f][0];
                    refl_4[f][1] += y4[f][1];
                }
            }
        }
    } else {
        let pos0 = cold.y_strips_ring_pos & T_REFL_INLINE_RING_MASK;
        for (f, cf) in core_4.iter().enumerate() {
            let p = (pos0 + f) & T_REFL_INLINE_RING_MASK;
            cold.y_strips_ring_l[p] = cf.y_strips[0];
            cold.y_strips_ring_r[p] = if mono_fast {
                cf.y_strips[0]
            } else {
                cf.y_strips[1]
            };
        }
        cold.y_strips_ring_pos = (pos0 + 4) & T_REFL_INLINE_RING_MASK;
        for b in 0..active_refl_banks {
            let dec = &cold.refl_decoded[b];
            if dec.active_count == 0 {
                continue;
            }
            if mono_fast && dec.mono_symmetric {
                let y4 = dec.step_mono_chunk4::<B>(
                    &mut cold.refl_damp[b],
                    &cold.y_strips_ring_l,
                    pos0,
                    T_REFL_INLINE_RING_MASK,
                );
                for f in 0..4 {
                    refl_4[f][0] += y4[f];
                    refl_4[f][1] += y4[f];
                }
            } else {
                let y4 = dec.step_stereo_chunk4::<B>(
                    &mut cold.refl_damp[b],
                    &cold.y_strips_ring_l,
                    &cold.y_strips_ring_r,
                    pos0,
                    T_REFL_INLINE_RING_MASK,
                );
                for f in 0..4 {
                    refl_4[f][0] += y4[f][0];
                    refl_4[f][1] += y4[f][1];
                }
            }
        }
    }
    Some(refl_4)
}

/// Evaluates the unified `1x` `T` bus (`[16, 32, 48, 64]` continuous-lag damped reflections +
/// `[1, 2, 3, 4]` `TransportQuad`s + Schroeder FDN), sums `y = y_strips + y_T + G_di * u_pdc`,
/// applies optional post-sum `PooledBusQ` and `slot 31 L/R` stereo AM gains (`0-ULP` chunk parity).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn step_unified_1x_t_and_sum<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    reads: &[QuadTopRead; TRANSPORT_MAX_QUADS],
    core_out: &CoreFrameOut,
    u_1x_raw: [f32; 2],
    u_1x_post_front: [f32; 2],
    mono_fast: bool,
    precomputed_refl: Option<[f32; 2]>,
    tel: &mut BlockTelemetry,
) -> Result<(f32, f32), VmError> {
    let g_di = slab.lite.g_di_lr;
    let use_refl_ext = slab.refl_ext_ring_active();
    let (active_refl_banks, ramp_rem, ramp_from_b) = {
        let cold = slab.cold();
        (
            cold.active_refl_banks,
            cold.tier_ramp_rem,
            cold.tier_ramp_from_banks as usize,
        )
    };
    let g_ramp = if ramp_rem > 0 {
        f32::from(TIER_UPSHIFT_RAMP_FRAMES - ramp_rem) * INV_64
    } else {
        1.0
    };
    let quad_vt_causal_mask = slab.lite.quad_vt_causal_mask;
    let [uin_send, g_refl, q_post_mix, g_stereo_l] = B::fp16x4_to_f32x4(&[
        slab.lite.quad_uin_send_fp16,
        slab.lite.t_refl_gain_eff_fp16,
        slab.lite.q_post_mix_fp16,
        slab.lite.slot31_lr_gain_fp16[0],
    ]);
    let g_stereo_r = if slab.lite.slot31_lr_gain_fp16[1] == slab.lite.slot31_lr_gain_fp16[0] {
        g_stereo_l
    } else {
        fp16_to_f32(slab.lite.slot31_lr_gain_fp16[1])
    };
    let y_strips = core_out.y_strips;

    // 1. Write `u_1x_raw[n]` and read PDC-aligned `u_pdc = u_1x_raw[n - PDC]`.
    let u_pdc = {
        let cold = slab.cold_mut();
        let pos = cold.u_1x_ring_pos;
        cold.u_1x_ring_l[pos] = u_1x_raw[0];
        cold.u_1x_ring_r[pos] = if mono_fast { u_1x_raw[0] } else { u_1x_raw[1] };
        let pdc = cold.zoh.os_latency_samples;
        let read_idx = pos.wrapping_sub(pdc) & U1X_PDC_RING_MASK;
        let out = [cold.u_1x_ring_l[read_idx], cold.u_1x_ring_r[read_idx]];
        cold.u_1x_ring_pos = (pos + 1) & U1X_PDC_RING_MASK;
        out
    };

    // 2. Write `y_strips[n]` to shared `1x` reflection ring and evaluate `[16, 32, 48, 64]` reflections (`tau >= 1.0`).
    let mut refl_acc = if let Some(pre) = precomputed_refl {
        pre
    } else {
        let mut acc = [0.0_f32; 2];
        let cold = slab.cold_mut();
        if use_refl_ext {
            let pos = cold.y_strips_ring_pos & T_REFL_EXT_RING_MASK;
            let (ring_l, ring_r) = cold
                .refl_ext_ring
                .as_mut_slice()
                .split_at_mut(T_REFL_EXT_RING_CAP);
            ring_l[pos] = y_strips[0];
            ring_r[pos] = if mono_fast { y_strips[0] } else { y_strips[1] };
            cold.y_strips_ring_pos = (pos + 1) & T_REFL_EXT_RING_MASK;
            for b in 0..active_refl_banks {
                let dec = &cold.refl_decoded[b];
                if dec.active_count != 0 {
                    let bank_scale = if ramp_rem > 0 && b >= ramp_from_b {
                        g_ramp
                    } else {
                        1.0
                    };
                    if mono_fast && dec.mono_symmetric {
                        let y = dec.step_mono(
                            &mut cold.refl_damp[b],
                            ring_l,
                            pos,
                            T_REFL_EXT_RING_MASK,
                        );
                        let ys = if ramp_rem > 0 && b >= ramp_from_b {
                            y * bank_scale
                        } else {
                            y
                        };
                        acc[0] += ys;
                        acc[1] += ys;
                    } else {
                        let y = dec.step_stereo(
                            &mut cold.refl_damp[b],
                            ring_l,
                            ring_r,
                            pos,
                            T_REFL_EXT_RING_MASK,
                        );
                        if ramp_rem > 0 && b >= ramp_from_b {
                            acc[0] += y[0] * bank_scale;
                            acc[1] += y[1] * bank_scale;
                        } else {
                            acc[0] += y[0];
                            acc[1] += y[1];
                        }
                    }
                }
            }
        } else {
            let pos = cold.y_strips_ring_pos & T_REFL_INLINE_RING_MASK;
            cold.y_strips_ring_l[pos] = y_strips[0];
            cold.y_strips_ring_r[pos] = if mono_fast { y_strips[0] } else { y_strips[1] };
            cold.y_strips_ring_pos = (pos + 1) & T_REFL_INLINE_RING_MASK;
            for b in 0..active_refl_banks {
                let dec = &cold.refl_decoded[b];
                if dec.active_count != 0 {
                    let bank_scale = if ramp_rem > 0 && b >= ramp_from_b {
                        g_ramp
                    } else {
                        1.0
                    };
                    if mono_fast && dec.mono_symmetric {
                        let y = dec.step_mono(
                            &mut cold.refl_damp[b],
                            &cold.y_strips_ring_l,
                            pos,
                            T_REFL_INLINE_RING_MASK,
                        );
                        let ys = if ramp_rem > 0 && b >= ramp_from_b {
                            y * bank_scale
                        } else {
                            y
                        };
                        acc[0] += ys;
                        acc[1] += ys;
                    } else {
                        let y = dec.step_stereo(
                            &mut cold.refl_damp[b],
                            &cold.y_strips_ring_l,
                            &cold.y_strips_ring_r,
                            pos,
                            T_REFL_INLINE_RING_MASK,
                        );
                        if ramp_rem > 0 && b >= ramp_from_b {
                            acc[0] += y[0] * bank_scale;
                            acc[1] += y[1] * bank_scale;
                        } else {
                            acc[0] += y[0];
                            acc[1] += y[1];
                        }
                    }
                }
            }
        }
        acc
    };
    let _ = &mut refl_acc;

    // 3. Evaluate `[1, 2, 3, 4]` modulated `TransportQuad`s + Schroeder FDN + unitary freeze.
    let (wet_sum_l, wet_sum_r, sat) = {
        let cold = &mut slab.cold.as_mut_slice()[0];
        let active_q = cold.active_transport_quads.min(TRANSPORT_MAX_QUADS);
        let quad_refs = [
            &mut slab.lite.transport_quad0,
            &mut slab.full_delta.transport_quad1,
            &mut slab.pro_delta.transport_quad2,
            &mut slab.ultra_delta.transport_quad3,
        ];
        let mut y_wet = [(0.0_f32, 0.0_f32); TRANSPORT_MAX_QUADS];
        let mut prefix_sum = [(0.0_f32, 0.0_f32); TRANSPORT_MAX_QUADS];
        let (mut sum_l, mut sum_r) = (0.0_f32, 0.0_f32);
        let (mut wet_sum_l, mut wet_sum_r) = (0.0_f32, 0.0_f32);
        for q in 0..active_q {
            let eff = &cold.transport_quad_eff[q];
            let (yl, yr) = quad_refs[q].finish_post_convolver_output::<B>(eff, &reads[q]);
            y_wet[q] = (yl, yr);
            sum_l += yl;
            sum_r += yr;
            prefix_sum[q] = (sum_l, sum_r);
            let (ql, qr) = if eff.wet_scale.to_bits() == 1.0_f32.to_bits() {
                (yl, yr)
            } else {
                (eff.wet_scale * yl, eff.wet_scale * yr)
            };
            if ramp_rem > 0 && q >= ramp_from_b {
                wet_sum_l += ql * g_ramp;
                wet_sum_r += qr * g_ramp;
            } else {
                wet_sum_l += ql;
                wet_sum_r += qr;
            }
        }
        let inv_all = INV_ACTIVE_QUADS[active_q];
        let (mean_all_l, mean_all_r) = (sum_l * inv_all, sum_r * inv_all);
        let u_send_l = uin_send * u_1x_post_front[0];
        let u_send_r = uin_send * u_1x_post_front[1];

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
            let is_vt_causal = (quad_vt_causal_mask & (1 << q)) != 0;
            let feed_q = if is_vt_causal && q + 1 < active_q {
                core_out.causal_prefixes[q]
            } else {
                y_strips
            };
            let (mean_l, mean_r) = if is_vt_causal {
                let inv_p = INV_ACTIVE_QUADS[q + 1];
                (prefix_sum[q].0 * inv_p, prefix_sum[q].1 * inv_p)
            } else {
                (mean_all_l, mean_all_r)
            };
            let x_q = (feed_q[0] + u_send_l + ser_l, feed_q[1] + u_send_r + ser_r);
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
        (wet_sum_l, wet_sum_r, sat)
    };
    if sat {
        tel.sat_flags |= saturation_flags::FP16_SATURATED;
    }

    let y_t_l = g_refl * refl_acc[0] + wet_sum_l;
    let y_t_r = g_refl * refl_acc[1] + wet_sum_r;

    let sum_pre_q_l = scrub_and_flush_f32_bits(y_strips[0] + y_t_l + g_di[0] * u_pdc[0]);
    let sum_pre_q_r = if mono_fast && y_t_l.to_bits() == y_t_r.to_bits() {
        sum_pre_q_l
    } else {
        scrub_and_flush_f32_bits(y_strips[1] + y_t_r + g_di[1] * u_pdc[1])
    };

    // 4. Optional post-sum `PooledBusQ` (`0-ULP` bypassed when `q_post_mix == 0`).
    let [post_l, post_r] = if q_post_mix > 0.0 {
        let hoisted = slab.cold().op_n_pre_hoisted;
        slab.cold_mut().pooled_q_post.step_blended_stereo(
            sum_pre_q_l,
            sum_pre_q_r,
            q_post_mix,
            &hoisted,
        )
    } else {
        [sum_pre_q_l, sum_pre_q_r]
    };

    Ok((
        canonicalize_zero_f32_bits(g_stereo_l * post_l),
        canonicalize_zero_f32_bits(g_stereo_r * post_r),
    ))
}
