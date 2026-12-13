//! `SONA v5.0` Strip-Major register-pinned core micro-chunk runner (`StereoVec8` 8-lane stereo +
//! `KernelVec4` `1 -> 1` mono fast path, `HB31_LIVE` `2Ch`/`1Ch` + `Master` `2Ch`/`1Ch`
//! oversampling, post-upsampler `PooledBusP` with `sub == 0` `TSYN` relock, gated `Node 1`
//! mid-strip feedback, and stereo-symmetric `D_0` CIC accumulation; `#![no_std]`, `!alloc`,
//! `#![forbid(unsafe_code)]`, `ADR-0030`).

#![forbid(unsafe_code)]

mod strips;

use dnam_kernels::{
    CarrierBasisWeightsVec4, KernelVec4, StereoVec8, decim47_live_table_index,
    decim63_master_table_index, sharp3_table_index,
};

use strips::{run_strips_mono_m, run_strips_stereo_m};

use crate::graph::GraphBackend;
use crate::graph::oversample::{RenderMode, strip_core_mode_for};
use crate::graph::pooled_bus::{
    PooledPStepParams, step_pooled_p_subsample, step_pooled_p_subsample_mono4,
};
use crate::math::fp16_to_f32;

use super::super::layout::SonaHotSlab;

#[inline(always)]
fn build_pooled_p_params<B: GraphBackend>(slab: &SonaHotSlab<'_, B>) -> PooledPStepParams<B::Vec4> {
    PooledPStepParams {
        t1_params: slab.cold().t1_plus_params,
        basis_w: CarrierBasisWeightsVec4 {
            w0: B::fp16x4_to_vec4(&slab.lite.carrier_basis_w_fp16[0]),
            w1: B::fp16x4_to_vec4(&slab.lite.carrier_basis_w_fp16[1]),
            w2: B::fp16x4_to_vec4(&slab.lite.carrier_basis_w_fp16[2]),
        },
        st_cos: B::fp16x4_to_vec4(&slab.lite.phasor_st_cos_fp16),
        st_sin: B::fp16x4_to_vec4(&slab.lite.phasor_st_sin_fp16),
        op_p_gain: fp16_to_f32(slab.lite.op_p_gain_fp16),
    }
}

/// Relocks `Pooled P` `Q0.32` phasors at host-frame boundary (`sub == 0`) against captured
/// `ControlBus` `TSYN` `Q64`/`Q32` phase lock whenever active (`0-ULP` `Live 2x <-> Master 4x <->
/// 384 kHz` LFO phase parity and `0-ULP` `process(1) == process(4)` parity).
#[inline(always)]
fn apply_tsyn_phase_relock<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    relock: Option<(u8, [u32; 4])>,
) {
    if let Some((mask, phases)) = relock {
        let mut j = 0_usize;
        while j < 4 {
            if (mask & (1 << j)) != 0 {
                slab.lite.phasors.phase[j] = phases[j];
            }
            j += 1;
        }
    }
}

/// Captures current `TSYN` lock mask + phases from `ControlBus` if active (`0 FDIV`).
#[inline(always)]
pub(super) fn capture_tsyn_relock<B: GraphBackend>(
    slab: &SonaHotSlab<'_, B>,
) -> Option<(u8, [u32; 4])> {
    slab.cold().ctrl_bus.as_ref().and_then(|bus| {
        if bus.tempo_lock.active && bus.tempo_lock.lock_mask != 0 {
            Some((bus.tempo_lock.lock_mask, bus.lfo_phase_q32))
        } else {
            None
        }
    })
}

/// Steps ONE host frame through `Upsample -> Pooled P -> Strips -> Downsample` (`0-ULP` identical
/// to each frame of [`run_core_chunk4`]).
#[inline]
pub(super) fn run_core_single_frame<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    u_in_lr: [f32; 2],
    mono_fast: bool,
    tsyn_relock: Option<(u8, [u32; 4])>,
) -> [f32; 2] {
    let (render_mode, m_core, node1_active) = {
        let c = slab.cold();
        (c.render_mode, c.zoh.m_core, c.node1_bridge.active)
    };
    let os_rate_idx = slab.lite.os_rate_idx;
    let strip_mode = strip_core_mode_for(render_mode, m_core);
    let p_active = slab.crossbar_active() || slab.lite.phasors.inc != [0; 4];
    let p_params = if p_active {
        build_pooled_p_params::<B>(slab)
    } else {
        PooledPStepParams {
            t1_params: slab.cold().t1_plus_params,
            basis_w: CarrierBasisWeightsVec4 {
                w0: <B::Vec4 as KernelVec4>::zero(),
                w1: <B::Vec4 as KernelVec4>::zero(),
                w2: <B::Vec4 as KernelVec4>::zero(),
            },
            st_cos: <B::Vec4 as KernelVec4>::splat(1.0),
            st_sin: <B::Vec4 as KernelVec4>::zero(),
            op_p_gain: 0.0,
        }
    };

    if p_active {
        apply_tsyn_phase_relock(slab, tsyn_relock);
    }

    if mono_fast {
        return match (render_mode, m_core) {
            (RenderMode::Live, 2) => {
                let mut u2 = slab.cold_mut().live_os_mono.upsample_mono(u_in_lr[0]);
                let mut p2 = [<B::Vec4 as KernelVec4>::zero(); 2];
                if p_active {
                    for sub in 0..2 {
                        let (car, sub_inj) = step_pooled_p_subsample_mono4::<B>(
                            &mut slab.lite.pooled_p,
                            &mut slab.lite.phasors,
                            u2[sub],
                            &p_params,
                        );
                        p2[sub] = car;
                        u2[sub] += sub_inj;
                    }
                }
                let y2 = run_strips_mono_m::<B, 2>(slab, &u2, &p2, strip_mode);
                let y = slab.cold_mut().live_os_mono.downsample_1ch_with_table(
                    y2[0],
                    y2[1],
                    decim47_live_table_index(os_rate_idx),
                );
                [y, y]
            }
            (RenderMode::Master, 4) => {
                let mut u4 = slab
                    .cold_mut()
                    .master_os
                    .fir_1ch
                    .upsample_1x_to_4x(u_in_lr[0]);
                let mut p4 = [<B::Vec4 as KernelVec4>::zero(); 4];
                if p_active {
                    for sub in 0..4 {
                        let (car, sub_inj) = step_pooled_p_subsample_mono4::<B>(
                            &mut slab.lite.pooled_p,
                            &mut slab.lite.phasors,
                            u4[sub],
                            &p_params,
                        );
                        p4[sub] = car;
                        u4[sub] += sub_inj;
                    }
                }
                let y4 = run_strips_mono_m::<B, 4>(slab, &u4, &p4, strip_mode);
                let y = slab
                    .cold_mut()
                    .master_os
                    .fir_1ch
                    .downsample_4x_to_1x_with_table(y4, decim63_master_table_index(os_rate_idx));
                [y, y]
            }
            (RenderMode::Master, 2) => {
                let mut u2 = slab
                    .cold_mut()
                    .master_os
                    .fir_1ch
                    .upsample_1x_to_2x(u_in_lr[0]);
                let mut p2 = [<B::Vec4 as KernelVec4>::zero(); 2];
                if p_active {
                    for sub in 0..2 {
                        let (car, sub_inj) = step_pooled_p_subsample_mono4::<B>(
                            &mut slab.lite.pooled_p,
                            &mut slab.lite.phasors,
                            u2[sub],
                            &p_params,
                        );
                        p2[sub] = car;
                        u2[sub] += sub_inj;
                    }
                }
                let y2 = run_strips_mono_m::<B, 2>(slab, &u2, &p2, strip_mode);
                let y = slab
                    .cold_mut()
                    .master_os
                    .fir_1ch
                    .downsample_2x_to_1x_with_table(y2, decim63_master_table_index(os_rate_idx));
                [y, y]
            }
            _ => {
                let mut u1 = [u_in_lr[0]];
                let mut p1 = [<B::Vec4 as KernelVec4>::zero(); 1];
                if p_active {
                    let (car, sub_inj) = step_pooled_p_subsample_mono4::<B>(
                        &mut slab.lite.pooled_p,
                        &mut slab.lite.phasors,
                        u1[0],
                        &p_params,
                    );
                    p1[0] = car;
                    u1[0] += sub_inj;
                }
                let y1 = run_strips_mono_m::<B, 1>(slab, &u1, &p1, strip_mode);
                let y = slab
                    .cold_mut()
                    .sharpener_1x_mono
                    .step_with_table(y1[0], sharp3_table_index(os_rate_idx));
                [y, y]
            }
        };
    }

    let node1_ret = if node1_active {
        let prev = slab.cold().node1_prev_s1_send;
        slab.cold_mut().node1_bridge.exchange_host_frame(&prev)
    } else {
        [[0.0; 2]; 4]
    };

    match (render_mode, m_core) {
        (RenderMode::Live, 2) => {
            let mut u2 = slab.lite.live_os.upsample_stereo(u_in_lr[0], u_in_lr[1]);
            let mut p2 = [B::Stereo8::zero(); 2];
            if p_active {
                for sub in 0..2 {
                    let (car, sub_inj) = step_pooled_p_subsample::<B>(
                        &mut slab.lite.pooled_p,
                        &mut slab.lite.phasors,
                        u2[sub],
                        &p_params,
                    );
                    p2[sub] = car;
                    u2[sub][0] += sub_inj[0];
                    u2[sub][1] += sub_inj[1];
                }
            }
            let n2 = [
                B::Stereo8::from_lr(
                    <B::Vec4 as KernelVec4>::splat(node1_ret[0][0]),
                    <B::Vec4 as KernelVec4>::splat(node1_ret[0][1]),
                ),
                B::Stereo8::from_lr(
                    <B::Vec4 as KernelVec4>::splat(node1_ret[1][0]),
                    <B::Vec4 as KernelVec4>::splat(node1_ret[1][1]),
                ),
            ];
            let (y2, s1) =
                run_strips_stereo_m::<B, 2>(slab, &u2, &p2, &n2, strip_mode, node1_active);
            if node1_active {
                slab.cold_mut().node1_prev_s1_send = s1;
            }
            slab.lite.live_os.downsample_2ch_with_table(
                y2[0],
                y2[1],
                decim47_live_table_index(os_rate_idx),
            )
        }
        (RenderMode::Master, 4) => {
            let mut u4 = slab
                .cold_mut()
                .master_os
                .fir_2ch
                .upsample_1x_to_4x(u_in_lr[0], u_in_lr[1]);
            let mut p4 = [B::Stereo8::zero(); 4];
            if p_active {
                for sub in 0..4 {
                    let (car, sub_inj) = step_pooled_p_subsample::<B>(
                        &mut slab.lite.pooled_p,
                        &mut slab.lite.phasors,
                        u4[sub],
                        &p_params,
                    );
                    p4[sub] = car;
                    u4[sub][0] += sub_inj[0];
                    u4[sub][1] += sub_inj[1];
                }
            }
            let n4 = core::array::from_fn(|sub| {
                B::Stereo8::from_lr(
                    <B::Vec4 as KernelVec4>::splat(node1_ret[sub][0]),
                    <B::Vec4 as KernelVec4>::splat(node1_ret[sub][1]),
                )
            });
            let (y4, s1) =
                run_strips_stereo_m::<B, 4>(slab, &u4, &p4, &n4, strip_mode, node1_active);
            if node1_active {
                slab.cold_mut().node1_prev_s1_send = s1;
            }
            slab.cold_mut()
                .master_os
                .fir_2ch
                .downsample_4x_to_1x_with_table(y4, decim63_master_table_index(os_rate_idx))
        }
        (RenderMode::Master, 2) => {
            let mut u2 = slab
                .cold_mut()
                .master_os
                .fir_2ch
                .upsample_1x_to_2x(u_in_lr[0], u_in_lr[1]);
            let mut p2 = [B::Stereo8::zero(); 2];
            if p_active {
                for sub in 0..2 {
                    let (car, sub_inj) = step_pooled_p_subsample::<B>(
                        &mut slab.lite.pooled_p,
                        &mut slab.lite.phasors,
                        u2[sub],
                        &p_params,
                    );
                    p2[sub] = car;
                    u2[sub][0] += sub_inj[0];
                    u2[sub][1] += sub_inj[1];
                }
            }
            let n2 = [
                B::Stereo8::from_lr(
                    <B::Vec4 as KernelVec4>::splat(node1_ret[0][0]),
                    <B::Vec4 as KernelVec4>::splat(node1_ret[0][1]),
                ),
                B::Stereo8::from_lr(
                    <B::Vec4 as KernelVec4>::splat(node1_ret[1][0]),
                    <B::Vec4 as KernelVec4>::splat(node1_ret[1][1]),
                ),
            ];
            let (y2, s1) =
                run_strips_stereo_m::<B, 2>(slab, &u2, &p2, &n2, strip_mode, node1_active);
            if node1_active {
                slab.cold_mut().node1_prev_s1_send = s1;
            }
            slab.cold_mut()
                .master_os
                .fir_2ch
                .downsample_2x_to_1x_with_table(y2, decim63_master_table_index(os_rate_idx))
        }
        _ => {
            let mut u1 = [u_in_lr];
            let mut p1 = [B::Stereo8::zero(); 1];
            if p_active {
                let (car, sub_inj) = step_pooled_p_subsample::<B>(
                    &mut slab.lite.pooled_p,
                    &mut slab.lite.phasors,
                    u1[0],
                    &p_params,
                );
                p1[0] = car;
                u1[0][0] += sub_inj[0];
                u1[0][1] += sub_inj[1];
            }
            let n1 = [B::Stereo8::from_lr(
                <B::Vec4 as KernelVec4>::splat(node1_ret[0][0]),
                <B::Vec4 as KernelVec4>::splat(node1_ret[0][1]),
            )];
            let (y1, s1) =
                run_strips_stereo_m::<B, 1>(slab, &u1, &p1, &n1, strip_mode, node1_active);
            if node1_active {
                slab.cold_mut().node1_prev_s1_send = s1;
            }
            slab.lite
                .sharpener_1x
                .step_with_table(y1[0], sharp3_table_index(os_rate_idx))
        }
    }
}

/// Strip-Major register-pinned `4`-frame causal micro-chunk runner (`4 * m_core` subsamples,
/// `0-ULP` bit-identical to 4 sequential [`run_core_single_frame`] calls).
#[inline]
pub(super) fn run_core_chunk4<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    u_in_4: &[[f32; 2]; 4],
    mono_fast: bool,
    tsyn_relock_4: &[Option<(u8, [u32; 4])>; 4],
) -> [[f32; 2]; 4] {
    let (render_mode, m_core, node1_active) = {
        let c = slab.cold();
        (c.render_mode, c.zoh.m_core, c.node1_bridge.active)
    };
    if node1_active {
        return [
            run_core_single_frame(slab, u_in_4[0], mono_fast, tsyn_relock_4[0]),
            run_core_single_frame(slab, u_in_4[1], mono_fast, tsyn_relock_4[1]),
            run_core_single_frame(slab, u_in_4[2], mono_fast, tsyn_relock_4[2]),
            run_core_single_frame(slab, u_in_4[3], mono_fast, tsyn_relock_4[3]),
        ];
    }

    let os_rate_idx = slab.lite.os_rate_idx;
    let strip_mode = strip_core_mode_for(render_mode, m_core);
    let p_active = slab.crossbar_active() || slab.lite.phasors.inc != [0; 4];
    let p_params = if p_active {
        build_pooled_p_params::<B>(slab)
    } else {
        PooledPStepParams {
            t1_params: slab.cold().t1_plus_params,
            basis_w: CarrierBasisWeightsVec4 {
                w0: <B::Vec4 as KernelVec4>::zero(),
                w1: <B::Vec4 as KernelVec4>::zero(),
                w2: <B::Vec4 as KernelVec4>::zero(),
            },
            st_cos: <B::Vec4 as KernelVec4>::splat(1.0),
            st_sin: <B::Vec4 as KernelVec4>::zero(),
            op_p_gain: 0.0,
        }
    };

    if mono_fast {
        return match (render_mode, m_core) {
            (RenderMode::Live, 2) => {
                let mut u8 = [0.0_f32; 8];
                let mut p8 = [<B::Vec4 as KernelVec4>::zero(); 8];
                for f in 0..4 {
                    if p_active {
                        apply_tsyn_phase_relock(slab, tsyn_relock_4[f]);
                    }
                    let s2 = slab.cold_mut().live_os_mono.upsample_mono(u_in_4[f][0]);
                    for sub in 0..2 {
                        let idx = f * 2 + sub;
                        u8[idx] = s2[sub];
                        if p_active {
                            let (car, sub_inj) = step_pooled_p_subsample_mono4::<B>(
                                &mut slab.lite.pooled_p,
                                &mut slab.lite.phasors,
                                u8[idx],
                                &p_params,
                            );
                            p8[idx] = car;
                            u8[idx] += sub_inj;
                        }
                    }
                }
                let y8 = run_strips_mono_m::<B, 8>(slab, &u8, &p8, strip_mode);
                let decim47_tbl = decim47_live_table_index(os_rate_idx);
                let mut out = [[0.0_f32; 2]; 4];
                for f in 0..4 {
                    let y = slab.cold_mut().live_os_mono.downsample_1ch_with_table(
                        y8[f * 2],
                        y8[f * 2 + 1],
                        decim47_tbl,
                    );
                    out[f] = [y, y];
                }
                out
            }
            (RenderMode::Master, 4) => {
                let mut u16 = [0.0_f32; 16];
                let mut p16 = [<B::Vec4 as KernelVec4>::zero(); 16];
                for f in 0..4 {
                    if p_active {
                        apply_tsyn_phase_relock(slab, tsyn_relock_4[f]);
                    }
                    let s4 = slab
                        .cold_mut()
                        .master_os
                        .fir_1ch
                        .upsample_1x_to_4x(u_in_4[f][0]);
                    for sub in 0..4 {
                        let idx = f * 4 + sub;
                        u16[idx] = s4[sub];
                        if p_active {
                            let (car, sub_inj) = step_pooled_p_subsample_mono4::<B>(
                                &mut slab.lite.pooled_p,
                                &mut slab.lite.phasors,
                                u16[idx],
                                &p_params,
                            );
                            p16[idx] = car;
                            u16[idx] += sub_inj;
                        }
                    }
                }
                let y16 = run_strips_mono_m::<B, 16>(slab, &u16, &p16, strip_mode);
                let decim63_tbl = decim63_master_table_index(os_rate_idx);
                let mut out = [[0.0_f32; 2]; 4];
                for f in 0..4 {
                    let b = f * 4;
                    let y = slab
                        .cold_mut()
                        .master_os
                        .fir_1ch
                        .downsample_4x_to_1x_with_table(
                            [y16[b], y16[b + 1], y16[b + 2], y16[b + 3]],
                            decim63_tbl,
                        );
                    out[f] = [y, y];
                }
                out
            }
            (RenderMode::Master, 2) => {
                let mut u8 = [0.0_f32; 8];
                let mut p8 = [<B::Vec4 as KernelVec4>::zero(); 8];
                for f in 0..4 {
                    if p_active {
                        apply_tsyn_phase_relock(slab, tsyn_relock_4[f]);
                    }
                    let s2 = slab
                        .cold_mut()
                        .master_os
                        .fir_1ch
                        .upsample_1x_to_2x(u_in_4[f][0]);
                    for sub in 0..2 {
                        let idx = f * 2 + sub;
                        u8[idx] = s2[sub];
                        if p_active {
                            let (car, sub_inj) = step_pooled_p_subsample_mono4::<B>(
                                &mut slab.lite.pooled_p,
                                &mut slab.lite.phasors,
                                u8[idx],
                                &p_params,
                            );
                            p8[idx] = car;
                            u8[idx] += sub_inj;
                        }
                    }
                }
                let y8 = run_strips_mono_m::<B, 8>(slab, &u8, &p8, strip_mode);
                let decim63_tbl = decim63_master_table_index(os_rate_idx);
                let mut out = [[0.0_f32; 2]; 4];
                for f in 0..4 {
                    let y = slab
                        .cold_mut()
                        .master_os
                        .fir_1ch
                        .downsample_2x_to_1x_with_table([y8[f * 2], y8[f * 2 + 1]], decim63_tbl);
                    out[f] = [y, y];
                }
                out
            }
            _ => {
                let mut u4 = [u_in_4[0][0], u_in_4[1][0], u_in_4[2][0], u_in_4[3][0]];
                let mut p4 = [<B::Vec4 as KernelVec4>::zero(); 4];
                if p_active {
                    for f in 0..4 {
                        apply_tsyn_phase_relock(slab, tsyn_relock_4[f]);
                        let (car, sub_inj) = step_pooled_p_subsample_mono4::<B>(
                            &mut slab.lite.pooled_p,
                            &mut slab.lite.phasors,
                            u4[f],
                            &p_params,
                        );
                        p4[f] = car;
                        u4[f] += sub_inj;
                    }
                }
                let y4 = run_strips_mono_m::<B, 4>(slab, &u4, &p4, strip_mode);
                let sharp_tbl = sharp3_table_index(os_rate_idx);
                let mut out = [[0.0_f32; 2]; 4];
                for f in 0..4 {
                    let y = slab
                        .cold_mut()
                        .sharpener_1x_mono
                        .step_with_table(y4[f], sharp_tbl);
                    out[f] = [y, y];
                }
                out
            }
        };
    }

    match (render_mode, m_core) {
        (RenderMode::Live, 2) => {
            let mut u8 = [[0.0_f32; 2]; 8];
            let mut p8 = [B::Stereo8::zero(); 8];
            for f in 0..4 {
                if p_active {
                    apply_tsyn_phase_relock(slab, tsyn_relock_4[f]);
                }
                let s2 = slab
                    .lite
                    .live_os
                    .upsample_stereo(u_in_4[f][0], u_in_4[f][1]);
                for sub in 0..2 {
                    let idx = f * 2 + sub;
                    u8[idx] = s2[sub];
                    if p_active {
                        let (car, sub_inj) = step_pooled_p_subsample::<B>(
                            &mut slab.lite.pooled_p,
                            &mut slab.lite.phasors,
                            u8[idx],
                            &p_params,
                        );
                        p8[idx] = car;
                        u8[idx][0] += sub_inj[0];
                        u8[idx][1] += sub_inj[1];
                    }
                }
            }
            let z8 = [B::Stereo8::zero(); 8];
            let (y8, _) = run_strips_stereo_m::<B, 8>(slab, &u8, &p8, &z8, strip_mode, false);
            let decim47_tbl = decim47_live_table_index(os_rate_idx);
            let mut out = [[0.0_f32; 2]; 4];
            for f in 0..4 {
                out[f] = slab.lite.live_os.downsample_2ch_with_table(
                    y8[f * 2],
                    y8[f * 2 + 1],
                    decim47_tbl,
                );
            }
            out
        }
        (RenderMode::Master, 4) => {
            let mut u16 = [[0.0_f32; 2]; 16];
            let mut p16 = [B::Stereo8::zero(); 16];
            for f in 0..4 {
                if p_active {
                    apply_tsyn_phase_relock(slab, tsyn_relock_4[f]);
                }
                let s4 = slab
                    .cold_mut()
                    .master_os
                    .fir_2ch
                    .upsample_1x_to_4x(u_in_4[f][0], u_in_4[f][1]);
                for sub in 0..4 {
                    let idx = f * 4 + sub;
                    u16[idx] = s4[sub];
                    if p_active {
                        let (car, sub_inj) = step_pooled_p_subsample::<B>(
                            &mut slab.lite.pooled_p,
                            &mut slab.lite.phasors,
                            u16[idx],
                            &p_params,
                        );
                        p16[idx] = car;
                        u16[idx][0] += sub_inj[0];
                        u16[idx][1] += sub_inj[1];
                    }
                }
            }
            let z16 = [B::Stereo8::zero(); 16];
            let (y16, _) = run_strips_stereo_m::<B, 16>(slab, &u16, &p16, &z16, strip_mode, false);
            let decim63_tbl = decim63_master_table_index(os_rate_idx);
            let mut out = [[0.0_f32; 2]; 4];
            for f in 0..4 {
                let b = f * 4;
                out[f] = slab
                    .cold_mut()
                    .master_os
                    .fir_2ch
                    .downsample_4x_to_1x_with_table(
                        [y16[b], y16[b + 1], y16[b + 2], y16[b + 3]],
                        decim63_tbl,
                    );
            }
            out
        }
        (RenderMode::Master, 2) => {
            let mut u8 = [[0.0_f32; 2]; 8];
            let mut p8 = [B::Stereo8::zero(); 8];
            for f in 0..4 {
                if p_active {
                    apply_tsyn_phase_relock(slab, tsyn_relock_4[f]);
                }
                let s2 = slab
                    .cold_mut()
                    .master_os
                    .fir_2ch
                    .upsample_1x_to_2x(u_in_4[f][0], u_in_4[f][1]);
                for sub in 0..2 {
                    let idx = f * 2 + sub;
                    u8[idx] = s2[sub];
                    if p_active {
                        let (car, sub_inj) = step_pooled_p_subsample::<B>(
                            &mut slab.lite.pooled_p,
                            &mut slab.lite.phasors,
                            u8[idx],
                            &p_params,
                        );
                        p8[idx] = car;
                        u8[idx][0] += sub_inj[0];
                        u8[idx][1] += sub_inj[1];
                    }
                }
            }
            let z8 = [B::Stereo8::zero(); 8];
            let (y8, _) = run_strips_stereo_m::<B, 8>(slab, &u8, &p8, &z8, strip_mode, false);
            let decim63_tbl = decim63_master_table_index(os_rate_idx);
            let mut out = [[0.0_f32; 2]; 4];
            for f in 0..4 {
                out[f] = slab
                    .cold_mut()
                    .master_os
                    .fir_2ch
                    .downsample_2x_to_1x_with_table([y8[f * 2], y8[f * 2 + 1]], decim63_tbl);
            }
            out
        }
        _ => {
            let mut u4 = *u_in_4;
            let mut p4 = [B::Stereo8::zero(); 4];
            if p_active {
                for f in 0..4 {
                    apply_tsyn_phase_relock(slab, tsyn_relock_4[f]);
                    let (car, sub_inj) = step_pooled_p_subsample::<B>(
                        &mut slab.lite.pooled_p,
                        &mut slab.lite.phasors,
                        u4[f],
                        &p_params,
                    );
                    p4[f] = car;
                    u4[f][0] += sub_inj[0];
                    u4[f][1] += sub_inj[1];
                }
            }
            let z4 = [B::Stereo8::zero(); 4];
            let (y4, _) = run_strips_stereo_m::<B, 4>(slab, &u4, &p4, &z4, strip_mode, false);
            let sharp_tbl = sharp3_table_index(os_rate_idx);
            let mut out = [[0.0_f32; 2]; 4];
            for f in 0..4 {
                out[f] = slab.lite.sharpener_1x.step_with_table(y4[f], sharp_tbl);
            }
            out
        }
    }
}
