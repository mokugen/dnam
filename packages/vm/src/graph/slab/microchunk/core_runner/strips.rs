//! Register-pinned `SONA v5.0` strip chunk runners (`StereoVec8` stereo + `KernelVec4` mono)
//! and cold `Master 4x` `Box2` + binomial `d_prev2` + extended `L_2` readout load/store helpers
//! (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `ADR-0030`).

#![forbid(unsafe_code)]

use dnam_kernels::{
    GpuVec4, InterleavedStereo8, KernelVec4, StereoVec8, StripCoreMode, StripMasterBox2StateMono4,
    StripMasterBox2StateStereo8, run_strip_v5_chunk_mono4, run_strip_v5_chunk_mono4_d0_sum,
    run_strip_v5_chunk_stereo8, run_strip_v5_chunk_stereo8_d0_sum, step_strip_v5_stereo8,
};

use crate::graph::GraphBackend;
use crate::graph::slab::layout::SonaHotSlab;

#[inline(always)]
fn load_box2_stereo8<B: GraphBackend>(
    src: &StripMasterBox2StateStereo8<InterleavedStereo8<GpuVec4>>,
) -> StripMasterBox2StateStereo8<B::Stereo8> {
    let mut out = StripMasterBox2StateStereo8::<B::Stereo8>::zero();
    for c in 0..4 {
        let (nl_l, nl_r) = src.s_box2[c].nonlin_prev.into_lr();
        out.s_box2[c].nonlin_prev = B::Stereo8::from_lr(
            <B::Vec4 as KernelVec4>::from_array(nl_l.to_array()),
            <B::Vec4 as KernelVec4>::from_array(nl_r.to_array()),
        );
        let (d2_l, d2_r) = src.s_box2[c].d_prev2.into_lr();
        out.s_box2[c].d_prev2 = B::Stereo8::from_lr(
            <B::Vec4 as KernelVec4>::from_array(d2_l.to_array()),
            <B::Vec4 as KernelVec4>::from_array(d2_r.to_array()),
        );
    }
    out.l2_ro_delay_ext = src.l2_ro_delay_ext;
    out
}

#[inline(always)]
fn store_box2_stereo8<B: GraphBackend>(
    dst: &mut StripMasterBox2StateStereo8<InterleavedStereo8<GpuVec4>>,
    src: &StripMasterBox2StateStereo8<B::Stereo8>,
) {
    for c in 0..4 {
        let (nl_l, nl_r) = src.s_box2[c].nonlin_prev.into_lr();
        dst.s_box2[c].nonlin_prev = InterleavedStereo8::from_lr(
            GpuVec4::from_array(nl_l.to_array()),
            GpuVec4::from_array(nl_r.to_array()),
        );
        let (d2_l, d2_r) = src.s_box2[c].d_prev2.into_lr();
        dst.s_box2[c].d_prev2 = InterleavedStereo8::from_lr(
            GpuVec4::from_array(d2_l.to_array()),
            GpuVec4::from_array(d2_r.to_array()),
        );
    }
    dst.l2_ro_delay_ext = src.l2_ro_delay_ext;
}

#[inline(always)]
fn load_box2_mono4<B: GraphBackend>(
    src: &StripMasterBox2StateMono4<GpuVec4>,
) -> StripMasterBox2StateMono4<B::Vec4> {
    let mut out = StripMasterBox2StateMono4::<B::Vec4>::zero();
    for c in 0..4 {
        out.s_box2[c].nonlin_prev =
            <B::Vec4 as KernelVec4>::from_array(src.s_box2[c].nonlin_prev.to_array());
        out.s_box2[c].d_prev2 =
            <B::Vec4 as KernelVec4>::from_array(src.s_box2[c].d_prev2.to_array());
    }
    out.l2_ro_delay_ext = src.l2_ro_delay_ext;
    out
}

#[inline(always)]
fn store_box2_mono4<B: GraphBackend>(
    dst: &mut StripMasterBox2StateMono4<GpuVec4>,
    src: &StripMasterBox2StateMono4<B::Vec4>,
) {
    for c in 0..4 {
        dst.s_box2[c].nonlin_prev = GpuVec4::from_array(src.s_box2[c].nonlin_prev.to_array());
        dst.s_box2[c].d_prev2 = GpuVec4::from_array(src.s_box2[c].d_prev2.to_array());
    }
    dst.l2_ro_delay_ext = src.l2_ro_delay_ext;
}

#[inline]
pub(super) fn run_strips_stereo_m<B: GraphBackend, const M: usize>(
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
pub(super) fn run_strips_mono_m<B: GraphBackend, const M: usize>(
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
