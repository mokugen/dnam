//! Strip-Major register-pinned `4`-frame (`4 * m_core` subsamples) causal micro-chunk core runner
//! (`0-ULP` bit-identical to 4 sequential `run_core_single_frame` calls; `#![no_std]`, `!alloc`,
//! `#![forbid(unsafe_code)]`, `ADR-0030`).

#![forbid(unsafe_code)]

use dnam_kernels::{
    CarrierBasisWeightsVec4, KernelVec4, StereoVec8, decim47_live_table_index,
    decim63_master_table_index, sharp3_table_index,
};

use super::strips::{run_strips_mono_m, run_strips_stereo_m};
use super::{
    CoreFrameOut, active_causal_prefix_mask, apply_tsyn_phase_relock, build_pooled_p_params,
};

use crate::graph::GraphBackend;
use crate::graph::oversample::{RenderMode, strip_core_mode_for};
use crate::graph::pooled_bus::{
    PooledPStepParams, step_pooled_p_subsample, step_pooled_p_subsample_mono4,
};
use crate::graph::slab::layout::SonaHotSlab;

/// Strip-Major register-pinned `4`-frame causal micro-chunk runner (`4 * m_core` subsamples,
/// `0-ULP` bit-identical to 4 sequential `run_core_single_frame` calls).
#[inline]
pub(in crate::graph::slab::microchunk) fn run_core_chunk4<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    u_in_4: &[[f32; 2]; 4],
    vt_1x_4: &[[[f32; 2]; 4]; 4],
    mono_fast: bool,
    tsyn_relock_4: &[Option<(u8, [u32; 4])>; 4],
) -> [CoreFrameOut; 4] {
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
                let (y8, cp8) = run_strips_mono_m::<B, 8>(slab, &u8, &p8, strip_mode, causal_mask);
                let tbl = decim47_live_table_index(os_rate_idx);
                let mut out = [CoreFrameOut::default(); 4];
                for f in 0..4 {
                    let y = slab.cold_mut().live_os_mono.downsample_1ch_with_table(
                        y8[f * 2],
                        y8[f * 2 + 1],
                        tbl,
                    );
                    out[f].y_strips = [y, y];
                    if causal_mask != 0 {
                        let cold = slab.cold_mut();
                        for q in 0..3 {
                            if (causal_mask & (1 << q)) != 0 {
                                let yq = cold.tier_live_os_1ch[q].downsample_1ch_with_table(
                                    cp8[q][f * 2],
                                    cp8[q][f * 2 + 1],
                                    tbl,
                                );
                                out[f].causal_prefixes[q] = [yq, yq];
                            }
                        }
                    }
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
                let (y16, cp16) =
                    run_strips_mono_m::<B, 16>(slab, &u16, &p16, strip_mode, causal_mask);
                let tbl = decim63_master_table_index(os_rate_idx);
                let mut out = [CoreFrameOut::default(); 4];
                for f in 0..4 {
                    let b = f * 4;
                    let y = slab
                        .cold_mut()
                        .master_os
                        .fir_1ch
                        .downsample_4x_to_1x_with_table(
                            [y16[b], y16[b + 1], y16[b + 2], y16[b + 3]],
                            tbl,
                        );
                    out[f].y_strips = [y, y];
                    if causal_mask != 0 {
                        let cold = slab.cold_mut();
                        for q in 0..3 {
                            if (causal_mask & (1 << q)) != 0 {
                                let yq = cold.tier_master_os_1ch[q].downsample_4x_to_1x_with_table(
                                    [cp16[q][b], cp16[q][b + 1], cp16[q][b + 2], cp16[q][b + 3]],
                                    tbl,
                                );
                                out[f].causal_prefixes[q] = [yq, yq];
                            }
                        }
                    }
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
                let (y8, cp8) = run_strips_mono_m::<B, 8>(slab, &u8, &p8, strip_mode, causal_mask);
                let tbl = decim63_master_table_index(os_rate_idx);
                let mut out = [CoreFrameOut::default(); 4];
                for f in 0..4 {
                    let y = slab
                        .cold_mut()
                        .master_os
                        .fir_1ch
                        .downsample_2x_to_1x_with_table([y8[f * 2], y8[f * 2 + 1]], tbl);
                    out[f].y_strips = [y, y];
                    if causal_mask != 0 {
                        let cold = slab.cold_mut();
                        for q in 0..3 {
                            if (causal_mask & (1 << q)) != 0 {
                                let yq = cold.tier_master_os_1ch[q].downsample_2x_to_1x_with_table(
                                    [cp8[q][f * 2], cp8[q][f * 2 + 1]],
                                    tbl,
                                );
                                out[f].causal_prefixes[q] = [yq, yq];
                            }
                        }
                    }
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
                let (y4, cp4) = run_strips_mono_m::<B, 4>(slab, &u4, &p4, strip_mode, causal_mask);
                let tbl = sharp3_table_index(os_rate_idx);
                let mut out = [CoreFrameOut::default(); 4];
                for f in 0..4 {
                    let y = slab
                        .cold_mut()
                        .sharpener_1x_mono
                        .step_with_table(y4[f], tbl);
                    out[f].y_strips = [y, y];
                    if causal_mask != 0 {
                        let cold = slab.cold_mut();
                        for q in 0..3 {
                            if (causal_mask & (1 << q)) != 0 {
                                let yq = cold.tier_sharpener_1ch[q].step_with_table(cp4[q][f], tbl);
                                out[f].causal_prefixes[q] = [yq, yq];
                            }
                        }
                    }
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
            let mut vt8 = [[[0.0_f32; 2]; 8]; 4];
            if vt_mask != 0 {
                let cold = slab.cold_mut();
                for t in 0..4 {
                    if (vt_mask & (1 << t)) != 0 {
                        for f in 0..4 {
                            let v2 = cold.tier_live_os_2ch[t]
                                .upsample_stereo(vt_1x_4[f][t][0], vt_1x_4[f][t][1]);
                            vt8[t][f * 2] = v2[0];
                            vt8[t][f * 2 + 1] = v2[1];
                        }
                    }
                }
            }
            let (y8, cp8) =
                run_strips_stereo_m::<B, 8>(slab, &u8, &p8, &vt8, strip_mode, causal_mask);
            let tbl = decim47_live_table_index(os_rate_idx);
            let mut out = [CoreFrameOut::default(); 4];
            for f in 0..4 {
                out[f].y_strips =
                    slab.lite
                        .live_os
                        .downsample_2ch_with_table(y8[f * 2], y8[f * 2 + 1], tbl);
                if causal_mask != 0 {
                    let cold = slab.cold_mut();
                    for q in 0..3 {
                        if (causal_mask & (1 << q)) != 0 {
                            out[f].causal_prefixes[q] = cold.tier_live_os_2ch[q]
                                .downsample_2ch_with_table(cp8[q][f * 2], cp8[q][f * 2 + 1], tbl);
                        }
                    }
                }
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
            let mut vt16 = [[[0.0_f32; 2]; 16]; 4];
            if vt_mask != 0 {
                let cold = slab.cold_mut();
                for t in 0..4 {
                    if (vt_mask & (1 << t)) != 0 {
                        for f in 0..4 {
                            let v4 = cold.tier_master_os_2ch[t]
                                .upsample_1x_to_4x(vt_1x_4[f][t][0], vt_1x_4[f][t][1]);
                            let b = f * 4;
                            vt16[t][b] = v4[0];
                            vt16[t][b + 1] = v4[1];
                            vt16[t][b + 2] = v4[2];
                            vt16[t][b + 3] = v4[3];
                        }
                    }
                }
            }
            let (y16, cp16) =
                run_strips_stereo_m::<B, 16>(slab, &u16, &p16, &vt16, strip_mode, causal_mask);
            let tbl = decim63_master_table_index(os_rate_idx);
            let mut out = [CoreFrameOut::default(); 4];
            for f in 0..4 {
                let b = f * 4;
                out[f].y_strips = slab
                    .cold_mut()
                    .master_os
                    .fir_2ch
                    .downsample_4x_to_1x_with_table(
                        [y16[b], y16[b + 1], y16[b + 2], y16[b + 3]],
                        tbl,
                    );
                if causal_mask != 0 {
                    let cold = slab.cold_mut();
                    for q in 0..3 {
                        if (causal_mask & (1 << q)) != 0 {
                            out[f].causal_prefixes[q] = cold.tier_master_os_2ch[q]
                                .downsample_4x_to_1x_with_table(
                                    [cp16[q][b], cp16[q][b + 1], cp16[q][b + 2], cp16[q][b + 3]],
                                    tbl,
                                );
                        }
                    }
                }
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
            let mut vt8 = [[[0.0_f32; 2]; 8]; 4];
            if vt_mask != 0 {
                let cold = slab.cold_mut();
                for t in 0..4 {
                    if (vt_mask & (1 << t)) != 0 {
                        for f in 0..4 {
                            let v2 = cold.tier_master_os_2ch[t]
                                .upsample_1x_to_2x(vt_1x_4[f][t][0], vt_1x_4[f][t][1]);
                            vt8[t][f * 2] = v2[0];
                            vt8[t][f * 2 + 1] = v2[1];
                        }
                    }
                }
            }
            let (y8, cp8) =
                run_strips_stereo_m::<B, 8>(slab, &u8, &p8, &vt8, strip_mode, causal_mask);
            let tbl = decim63_master_table_index(os_rate_idx);
            let mut out = [CoreFrameOut::default(); 4];
            for f in 0..4 {
                out[f].y_strips = slab
                    .cold_mut()
                    .master_os
                    .fir_2ch
                    .downsample_2x_to_1x_with_table([y8[f * 2], y8[f * 2 + 1]], tbl);
                if causal_mask != 0 {
                    let cold = slab.cold_mut();
                    for q in 0..3 {
                        if (causal_mask & (1 << q)) != 0 {
                            out[f].causal_prefixes[q] = cold.tier_master_os_2ch[q]
                                .downsample_2x_to_1x_with_table(
                                    [cp8[q][f * 2], cp8[q][f * 2 + 1]],
                                    tbl,
                                );
                        }
                    }
                }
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
            let mut vt4 = [[[0.0_f32; 2]; 4]; 4];
            if vt_mask != 0 {
                for t in 0..4 {
                    if (vt_mask & (1 << t)) != 0 {
                        for f in 0..4 {
                            vt4[t][f] = vt_1x_4[f][t];
                        }
                    }
                }
            }
            let (y4, cp4) =
                run_strips_stereo_m::<B, 4>(slab, &u4, &p4, &vt4, strip_mode, causal_mask);
            let tbl = sharp3_table_index(os_rate_idx);
            let mut out = [CoreFrameOut::default(); 4];
            for f in 0..4 {
                out[f].y_strips = slab.lite.sharpener_1x.step_with_table(y4[f], tbl);
                if causal_mask != 0 {
                    let cold = slab.cold_mut();
                    for q in 0..3 {
                        if (causal_mask & (1 << q)) != 0 {
                            out[f].causal_prefixes[q] =
                                cold.tier_sharpener_2ch[q].step_with_table(cp4[q][f], tbl);
                        }
                    }
                }
            }
            out
        }
    }
}
