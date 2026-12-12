//! `SONA v5.0` Strip-Major register-pinned core micro-chunk runner (`StereoVec8` 8-lane stereo +
//! `KernelVec4` `1 -> 1` mono fast path, `HB31_LIVE` `2Ch`/`1Ch` + `Master` `2Ch`/`1Ch`
//! oversampling, post-upsampler `PooledBusP` with `sub == 0` `TSYN` relock, gated `Node 1`
//! mid-strip feedback, and stereo-symmetric `D_0` CIC accumulation; `#![no_std]`, `!alloc`,
//! `#![forbid(unsafe_code)]`, `ADR-0030`).

#![forbid(unsafe_code)]

use dnam_kernels::{
    CarrierBasisWeightsVec4, GpuVec4, InterleavedStereo8, KernelVec4, StereoVec8, StripCoreMode,
    StripMasterBox2StateMono4, StripMasterBox2StateStereo8, run_strip_v5_chunk_mono4,
    run_strip_v5_chunk_mono4_d0_sum, run_strip_v5_chunk_stereo8, run_strip_v5_chunk_stereo8_d0_sum,
    step_strip_v5_stereo8,
};

#[inline(always)]
fn load_box2_stereo8<B: GraphBackend>(
    src: &StripMasterBox2StateStereo8<InterleavedStereo8<GpuVec4>>,
) -> StripMasterBox2StateStereo8<B::Stereo8> {
    let mut out = StripMasterBox2StateStereo8::<B::Stereo8>::zero();
    for c in 0..4 {
        let (l, r) = src.s_box2[c].nonlin_prev.into_lr();
        out.s_box2[c].nonlin_prev = B::Stereo8::from_lr(
            <B::Vec4 as KernelVec4>::from_array(l.to_array()),
            <B::Vec4 as KernelVec4>::from_array(r.to_array()),
        );
    }
    out
}

#[inline(always)]
fn store_box2_stereo8<B: GraphBackend>(
    dst: &mut StripMasterBox2StateStereo8<InterleavedStereo8<GpuVec4>>,
    src: &StripMasterBox2StateStereo8<B::Stereo8>,
) {
    for c in 0..4 {
        let (l, r) = src.s_box2[c].nonlin_prev.into_lr();
        dst.s_box2[c].nonlin_prev = InterleavedStereo8::from_lr(
            GpuVec4::from_array(l.to_array()),
            GpuVec4::from_array(r.to_array()),
        );
    }
}

#[inline(always)]
fn load_box2_mono4<B: GraphBackend>(
    src: &StripMasterBox2StateMono4<GpuVec4>,
) -> StripMasterBox2StateMono4<B::Vec4> {
    let mut out = StripMasterBox2StateMono4::<B::Vec4>::zero();
    for c in 0..4 {
        out.s_box2[c].nonlin_prev =
            <B::Vec4 as KernelVec4>::from_array(src.s_box2[c].nonlin_prev.to_array());
    }
    out
}

#[inline(always)]
fn store_box2_mono4<B: GraphBackend>(
    dst: &mut StripMasterBox2StateMono4<GpuVec4>,
    src: &StripMasterBox2StateMono4<B::Vec4>,
) {
    for c in 0..4 {
        dst.s_box2[c].nonlin_prev = GpuVec4::from_array(src.s_box2[c].nonlin_prev.to_array());
    }
}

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

#[inline]
fn run_strips_stereo_m<B: GraphBackend, const M: usize>(
    slab: &mut SonaHotSlab<'_, B>,
    u_core: &[[f32; 2]; M],
    p_car: &[B::Stereo8; M],
    node1_inj: &[B::Stereo8; M],
    mode: StripCoreMode,
    capture_s1: bool,
) -> ([[f32; 2]; M], [[f32; 2]; 4]) {
    let active_strips = slab.cold().active_strips;
    let is_master4x = matches!(mode, StripCoreMode::Master4x);
    let mut sum = [[0.0_f32; 2]; M];
    let mut s1_capture = [[0.0_f32; 2]; 4];

    // Strip 0: register-pinned across all M subsamples, accumulating D_0 stereo-symmetric env.
    {
        let meta0 = slab.cold().strip_meta[0];
        let params0 = slab.lite.strip0_params.decode_to_kernel_params::<B>(&meta0);
        let mut st0 = slab.lite.strip0_state.load_stereo8::<B>();
        let mut b2_opt = if is_master4x {
            Some(load_box2_stereo8::<B>(
                &slab.cold().master_os.box2_stereo[0],
            ))
        } else {
            None
        };
        let d0_sum = if !capture_s1 {
            let (out0, sum_d0) = run_strip_v5_chunk_stereo8_d0_sum::<B::Stereo8, M>(
                u_core,
                p_car,
                node1_inj,
                mode,
                &mut st0,
                b2_opt.as_mut(),
                &params0,
            );
            sum = out0;
            sum_d0
        } else {
            let mut acc_d0 = <B::Vec4 as KernelVec4>::zero();
            let mut m = 0_usize;
            while m < M {
                let step = step_strip_v5_stereo8(
                    u_core[m],
                    p_car[m],
                    node1_inj[m],
                    mode,
                    &mut st0,
                    b2_opt.as_mut(),
                    &params0,
                );
                sum[m] = step.out;
                acc_d0 = acc_d0.add(step.d0_sym_env);
                if m < 4 {
                    let (sl, sr) = step.s1_out.into_lr();
                    let la = sl.to_array();
                    let ra = sr.to_array();
                    s1_capture[m] = [
                        0.25 * ((la[0] + la[1]) + (la[2] + la[3])),
                        0.25 * ((ra[0] + ra[1]) + (ra[2] + ra[3])),
                    ];
                }
                m += 1;
            }
            acc_d0
        };
        slab.lite.strip0_state.store_stereo8::<B>(&st0);
        if let Some(b2) = b2_opt {
            store_box2_stereo8::<B>(&mut slab.cold_mut().master_os.box2_stereo[0], &b2);
        }
        let d0_arr = d0_sum.to_array();
        let cold = slab.cold_mut();
        for l in 0..4 {
            cold.d0_env_accum[l] += d0_arr[l];
        }
        cold.d0_env_sub_count = cold.d0_env_sub_count.wrapping_add(M as u32);
    }

    // Strips 1..active_strips: pure register-pinned chunk runner.
    let mut s = 1_usize;
    while s < active_strips {
        let meta = slab.cold().strip_meta[s];
        let params = slab.strip_params(s).decode_to_kernel_params::<B>(&meta);
        let mut st = slab.strip_state(s).load_stereo8::<B>();
        let mut b2_opt = if is_master4x {
            Some(load_box2_stereo8::<B>(
                &slab.cold().master_os.box2_stereo[s],
            ))
        } else {
            None
        };
        let (out_s, _) = run_strip_v5_chunk_stereo8::<B::Stereo8, M>(
            u_core,
            p_car,
            node1_inj,
            mode,
            &mut st,
            b2_opt.as_mut(),
            &params,
        );
        slab.strip_state_mut(s).store_stereo8::<B>(&st);
        if let Some(b2) = b2_opt {
            store_box2_stereo8::<B>(&mut slab.cold_mut().master_os.box2_stereo[s], &b2);
        }
        let mut m = 0_usize;
        while m < M {
            sum[m][0] += out_s[m][0];
            sum[m][1] += out_s[m][1];
            m += 1;
        }
        s += 1;
    }

    (sum, s1_capture)
}

#[inline]
fn run_strips_mono_m<B: GraphBackend, const M: usize>(
    slab: &mut SonaHotSlab<'_, B>,
    u_core: &[f32; M],
    p_car: &[B::Vec4; M],
    mode: StripCoreMode,
) -> [f32; M] {
    let active_strips = slab.cold().active_strips;
    let is_master4x = matches!(mode, StripCoreMode::Master4x);
    let zeros = [<B::Vec4 as KernelVec4>::zero(); M];
    let mut sum;

    {
        let meta0 = slab.cold().strip_meta[0];
        let params0 = slab.lite.strip0_params.decode_to_kernel_params::<B>(&meta0);
        let mut st0 = slab.lite.strip0_state.load_mono4::<B>();
        let mut b2_opt = if is_master4x {
            Some(load_box2_mono4::<B>(&slab.cold().master_os.box2_mono[0]))
        } else {
            None
        };
        let (out0, d0_sum) = run_strip_v5_chunk_mono4_d0_sum::<B::Vec4, M>(
            u_core,
            p_car,
            &zeros,
            mode,
            &mut st0,
            b2_opt.as_mut(),
            &params0,
        );
        sum = out0;
        slab.lite.strip0_state.store_mono4::<B>(&st0);
        if let Some(b2) = b2_opt {
            store_box2_mono4::<B>(&mut slab.cold_mut().master_os.box2_mono[0], &b2);
        }
        let d0_arr = d0_sum.to_array();
        let cold = slab.cold_mut();
        for l in 0..4 {
            cold.d0_env_accum[l] += d0_arr[l];
        }
        cold.d0_env_sub_count = cold.d0_env_sub_count.wrapping_add(M as u32);
    }

    let mut s = 1_usize;
    while s < active_strips {
        let meta = slab.cold().strip_meta[s];
        let params = slab.strip_params(s).decode_to_kernel_params::<B>(&meta);
        let mut st = slab.strip_state(s).load_mono4::<B>();
        let mut b2_opt = if is_master4x {
            Some(load_box2_mono4::<B>(&slab.cold().master_os.box2_mono[s]))
        } else {
            None
        };
        let (out_s, _) = run_strip_v5_chunk_mono4::<B::Vec4, M>(
            u_core,
            p_car,
            &zeros,
            mode,
            &mut st,
            b2_opt.as_mut(),
            &params,
        );
        slab.strip_state_mut(s).store_mono4::<B>(&st);
        if let Some(b2) = b2_opt {
            store_box2_mono4::<B>(&mut slab.cold_mut().master_os.box2_mono[s], &b2);
        }
        let mut m = 0_usize;
        while m < M {
            sum[m] += out_s[m];
            m += 1;
        }
        s += 1;
    }
    sum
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
                let y = slab.cold_mut().live_os_mono.downsample_1ch(y2[0], y2[1]);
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
                let y = slab.cold_mut().master_os.fir_1ch.downsample_4x_to_1x(y4);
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
                let y = slab.cold_mut().master_os.fir_1ch.downsample_2x_to_1x(y2);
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
                [y1[0], y1[0]]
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
            slab.lite.live_os.downsample_2ch(y2[0], y2[1])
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
            slab.cold_mut().master_os.fir_2ch.downsample_4x_to_1x(y4)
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
            slab.cold_mut().master_os.fir_2ch.downsample_2x_to_1x(y2)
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
            y1[0]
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
                let mut out = [[0.0_f32; 2]; 4];
                for f in 0..4 {
                    let y = slab
                        .cold_mut()
                        .live_os_mono
                        .downsample_1ch(y8[f * 2], y8[f * 2 + 1]);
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
                let mut out = [[0.0_f32; 2]; 4];
                for f in 0..4 {
                    let b = f * 4;
                    let y = slab.cold_mut().master_os.fir_1ch.downsample_4x_to_1x([
                        y16[b],
                        y16[b + 1],
                        y16[b + 2],
                        y16[b + 3],
                    ]);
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
                let mut out = [[0.0_f32; 2]; 4];
                for f in 0..4 {
                    let y = slab
                        .cold_mut()
                        .master_os
                        .fir_1ch
                        .downsample_2x_to_1x([y8[f * 2], y8[f * 2 + 1]]);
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
                [[y4[0]; 2], [y4[1]; 2], [y4[2]; 2], [y4[3]; 2]]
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
            let mut out = [[0.0_f32; 2]; 4];
            for f in 0..4 {
                out[f] = slab.lite.live_os.downsample_2ch(y8[f * 2], y8[f * 2 + 1]);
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
            let mut out = [[0.0_f32; 2]; 4];
            for f in 0..4 {
                let b = f * 4;
                out[f] = slab.cold_mut().master_os.fir_2ch.downsample_4x_to_1x([
                    y16[b],
                    y16[b + 1],
                    y16[b + 2],
                    y16[b + 3],
                ]);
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
            let mut out = [[0.0_f32; 2]; 4];
            for f in 0..4 {
                out[f] = slab
                    .cold_mut()
                    .master_os
                    .fir_2ch
                    .downsample_2x_to_1x([y8[f * 2], y8[f * 2 + 1]]);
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
            y4
        }
    }
}
