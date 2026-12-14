//! `SONA v5.0` Strip-Major register-pinned core micro-chunk runner (`StereoVec8` 8-lane stereo +
//! `KernelVec4` `1 -> 1` mono fast path, `HB31_LIVE` `2Ch`/`1Ch` + `Master` `2Ch`/`1Ch`
//! oversampling, post-upsampler `PooledBusP` with `sub == 0` `TSYN` relock, `0`-cycle gated
//! tier-causal `v_T <= t(s)` upsampling & `y_strips_<=q` decimation, and stereo-symmetric `D_0`
//! CIC accumulation; `#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `ADR-0030`).

#![forbid(unsafe_code)]

mod chunk4;
mod strips;

pub(super) use chunk4::run_core_chunk4;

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

/// Decimated `1x` outputs of [`run_core_single_frame`] (`y_strips` + optional tier-causal
/// `y_strips_<=q` prefixes for `q in 0..3`).
#[derive(Copy, Clone, Debug, Default)]
pub(super) struct CoreFrameOut {
    pub y_strips: [f32; 2],
    pub causal_prefixes: [[f32; 2]; 3],
}

#[inline(always)]
pub(super) fn build_pooled_p_params<B: GraphBackend>(
    slab: &SonaHotSlab<'_, B>,
) -> PooledPStepParams<B::Vec4> {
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
pub(super) fn apply_tsyn_phase_relock<B: GraphBackend>(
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

/// Returns the bitmask (`bits 0..3`) of lower tiers `q < active_q - 1` whose `TransportQuad q`
/// actively exports `v_T` taps and therefore requires tier-causal `y_strips_<=q` decimation.
#[inline(always)]
pub(super) fn active_causal_prefix_mask<B: GraphBackend>(slab: &SonaHotSlab<'_, B>) -> u8 {
    let active_q = slab.cold().active_transport_quads;
    if active_q <= 1 {
        0
    } else {
        slab.lite.quad_vt_causal_mask & ((1_u8 << (active_q - 1)) - 1)
    }
}

/// Steps ONE host frame through `Upsample -> Pooled P -> Strip-Highway -> Downsample` (`0-ULP`
/// identical to each frame of [`run_core_chunk4`]).
#[inline]
pub(super) fn run_core_single_frame<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    u_in_lr: [f32; 2],
    vt_1x: &[[f32; 2]; 4],
    mono_fast: bool,
    tsyn_relock: Option<(u8, [u32; 4])>,
) -> CoreFrameOut {
    let (render_mode, m_core) = {
        let c = slab.cold();
        (c.render_mode, c.zoh.m_core)
    };
    let os_rate_idx = slab.lite.os_rate_idx;
    let vt_mask = slab.lite.vt_tier_active_mask;
    let causal_mask = active_causal_prefix_mask(slab);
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
                let (y2, cp2) = run_strips_mono_m::<B, 2>(slab, &u2, &p2, strip_mode, causal_mask);
                let tbl = decim47_live_table_index(os_rate_idx);
                let y = slab
                    .cold_mut()
                    .live_os_mono
                    .downsample_1ch_with_table(y2[0], y2[1], tbl);
                let mut causal_prefixes = [[0.0_f32; 2]; 3];
                if causal_mask != 0 {
                    let cold = slab.cold_mut();
                    for q in 0..3 {
                        if (causal_mask & (1 << q)) != 0 {
                            let yq = cold.tier_live_os_1ch[q]
                                .downsample_1ch_with_table(cp2[q][0], cp2[q][1], tbl);
                            causal_prefixes[q] = [yq, yq];
                        }
                    }
                }
                CoreFrameOut {
                    y_strips: [y, y],
                    causal_prefixes,
                }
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
                let (y4, cp4) = run_strips_mono_m::<B, 4>(slab, &u4, &p4, strip_mode, causal_mask);
                let tbl = decim63_master_table_index(os_rate_idx);
                let y = slab
                    .cold_mut()
                    .master_os
                    .fir_1ch
                    .downsample_4x_to_1x_with_table(y4, tbl);
                let mut causal_prefixes = [[0.0_f32; 2]; 3];
                if causal_mask != 0 {
                    let cold = slab.cold_mut();
                    for q in 0..3 {
                        if (causal_mask & (1 << q)) != 0 {
                            let yq = cold.tier_master_os_1ch[q]
                                .downsample_4x_to_1x_with_table(cp4[q], tbl);
                            causal_prefixes[q] = [yq, yq];
                        }
                    }
                }
                CoreFrameOut {
                    y_strips: [y, y],
                    causal_prefixes,
                }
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
                let (y2, cp2) = run_strips_mono_m::<B, 2>(slab, &u2, &p2, strip_mode, causal_mask);
                let tbl = decim63_master_table_index(os_rate_idx);
                let y = slab
                    .cold_mut()
                    .master_os
                    .fir_1ch
                    .downsample_2x_to_1x_with_table(y2, tbl);
                let mut causal_prefixes = [[0.0_f32; 2]; 3];
                if causal_mask != 0 {
                    let cold = slab.cold_mut();
                    for q in 0..3 {
                        if (causal_mask & (1 << q)) != 0 {
                            let yq = cold.tier_master_os_1ch[q]
                                .downsample_2x_to_1x_with_table(cp2[q], tbl);
                            causal_prefixes[q] = [yq, yq];
                        }
                    }
                }
                CoreFrameOut {
                    y_strips: [y, y],
                    causal_prefixes,
                }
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
                let (y1, cp1) = run_strips_mono_m::<B, 1>(slab, &u1, &p1, strip_mode, causal_mask);
                let tbl = sharp3_table_index(os_rate_idx);
                let y = slab
                    .cold_mut()
                    .sharpener_1x_mono
                    .step_with_table(y1[0], tbl);
                let mut causal_prefixes = [[0.0_f32; 2]; 3];
                if causal_mask != 0 {
                    let cold = slab.cold_mut();
                    for q in 0..3 {
                        if (causal_mask & (1 << q)) != 0 {
                            let yq = cold.tier_sharpener_1ch[q].step_with_table(cp1[q][0], tbl);
                            causal_prefixes[q] = [yq, yq];
                        }
                    }
                }
                CoreFrameOut {
                    y_strips: [y, y],
                    causal_prefixes,
                }
            }
        };
    }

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
            let mut vt2 = [[[0.0_f32; 2]; 2]; 4];
            if vt_mask != 0 {
                let cold = slab.cold_mut();
                for t in 0..4 {
                    if (vt_mask & (1 << t)) != 0 {
                        vt2[t] = cold.tier_live_os_2ch[t].upsample_stereo(vt_1x[t][0], vt_1x[t][1]);
                    }
                }
            }
            let (y2, cp2) =
                run_strips_stereo_m::<B, 2>(slab, &u2, &p2, &vt2, strip_mode, causal_mask);
            let tbl = decim47_live_table_index(os_rate_idx);
            let y_strips = slab
                .lite
                .live_os
                .downsample_2ch_with_table(y2[0], y2[1], tbl);
            let mut causal_prefixes = [[0.0_f32; 2]; 3];
            if causal_mask != 0 {
                let cold = slab.cold_mut();
                for q in 0..3 {
                    if (causal_mask & (1 << q)) != 0 {
                        causal_prefixes[q] = cold.tier_live_os_2ch[q]
                            .downsample_2ch_with_table(cp2[q][0], cp2[q][1], tbl);
                    }
                }
            }
            CoreFrameOut {
                y_strips,
                causal_prefixes,
            }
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
            let mut vt4 = [[[0.0_f32; 2]; 4]; 4];
            if vt_mask != 0 {
                let cold = slab.cold_mut();
                for t in 0..4 {
                    if (vt_mask & (1 << t)) != 0 {
                        vt4[t] =
                            cold.tier_master_os_2ch[t].upsample_1x_to_4x(vt_1x[t][0], vt_1x[t][1]);
                    }
                }
            }
            let (y4, cp4) =
                run_strips_stereo_m::<B, 4>(slab, &u4, &p4, &vt4, strip_mode, causal_mask);
            let tbl = decim63_master_table_index(os_rate_idx);
            let y_strips = slab
                .cold_mut()
                .master_os
                .fir_2ch
                .downsample_4x_to_1x_with_table(y4, tbl);
            let mut causal_prefixes = [[0.0_f32; 2]; 3];
            if causal_mask != 0 {
                let cold = slab.cold_mut();
                for q in 0..3 {
                    if (causal_mask & (1 << q)) != 0 {
                        causal_prefixes[q] =
                            cold.tier_master_os_2ch[q].downsample_4x_to_1x_with_table(cp4[q], tbl);
                    }
                }
            }
            CoreFrameOut {
                y_strips,
                causal_prefixes,
            }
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
            let mut vt2 = [[[0.0_f32; 2]; 2]; 4];
            if vt_mask != 0 {
                let cold = slab.cold_mut();
                for t in 0..4 {
                    if (vt_mask & (1 << t)) != 0 {
                        vt2[t] =
                            cold.tier_master_os_2ch[t].upsample_1x_to_2x(vt_1x[t][0], vt_1x[t][1]);
                    }
                }
            }
            let (y2, cp2) =
                run_strips_stereo_m::<B, 2>(slab, &u2, &p2, &vt2, strip_mode, causal_mask);
            let tbl = decim63_master_table_index(os_rate_idx);
            let y_strips = slab
                .cold_mut()
                .master_os
                .fir_2ch
                .downsample_2x_to_1x_with_table(y2, tbl);
            let mut causal_prefixes = [[0.0_f32; 2]; 3];
            if causal_mask != 0 {
                let cold = slab.cold_mut();
                for q in 0..3 {
                    if (causal_mask & (1 << q)) != 0 {
                        causal_prefixes[q] =
                            cold.tier_master_os_2ch[q].downsample_2x_to_1x_with_table(cp2[q], tbl);
                    }
                }
            }
            CoreFrameOut {
                y_strips,
                causal_prefixes,
            }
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
            let mut vt1 = [[[0.0_f32; 2]; 1]; 4];
            if vt_mask != 0 {
                for t in 0..4 {
                    if (vt_mask & (1 << t)) != 0 {
                        vt1[t] = [vt_1x[t]];
                    }
                }
            }
            let (y1, cp1) =
                run_strips_stereo_m::<B, 1>(slab, &u1, &p1, &vt1, strip_mode, causal_mask);
            let tbl = sharp3_table_index(os_rate_idx);
            let y_strips = slab.lite.sharpener_1x.step_with_table(y1[0], tbl);
            let mut causal_prefixes = [[0.0_f32; 2]; 3];
            if causal_mask != 0 {
                let cold = slab.cold_mut();
                for q in 0..3 {
                    if (causal_mask & (1 << q)) != 0 {
                        causal_prefixes[q] =
                            cold.tier_sharpener_2ch[q].step_with_table(cp1[q][0], tbl);
                    }
                }
            }
            CoreFrameOut {
                y_strips,
                causal_prefixes,
            }
        }
    }
}
