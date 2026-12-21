//! Register-pinned `SONA v5.0` causal lower-triangular Strip-Highway chunk runners
//! (`StereoVec8` stereo + `KernelVec4` mono, balanced intra-tier reduction for `0-ULP`
//! signed-permutation gauge invariance, and cold `Master 4x` `Box2` load/store helpers;
//! `#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `ADR-0030`, `ref[arch.topology.io-router]`).

#![forbid(unsafe_code)]

use dnam_kernels::{
    GpuVec4, InterleavedStereo8, KernelVec4, StereoVec8, StripCoreMode, StripHighwayChunkMono,
    StripHighwayChunkStereo, StripMasterBox2StateMono4, StripMasterBox2StateStereo8,
    run_strip_v5_chunk_mono4, run_strip_v5_chunk_mono4_d0_sum, run_strip_v5_chunk_stereo8,
    run_strip_v5_chunk_stereo8_d0_sum,
};

use crate::graph::GraphBackend;
use crate::graph::slab::layout::{SonaHotSlab, TIER_UPSHIFT_RAMP_FRAMES};

/// Exact IEEE-754 power-of-two reciprocal `1 / 64 = 0.015625` (`0 FDIV`, `REQ-5.4`).
const INV_64: f32 = 1.0 / (TIER_UPSHIFT_RAMP_FRAMES as f32);

const _: () = assert!(TIER_UPSHIFT_RAMP_FRAMES == 64 && INV_64 == 0.015_625);

#[inline(always)]
fn scale_stereo_m<const M: usize>(mut out: [[f32; 2]; M], g: f32) -> [[f32; 2]; M] {
    let mut m = 0_usize;
    while m < M {
        out[m][0] *= g;
        out[m][1] *= g;
        m += 1;
    }
    out
}

#[inline(always)]
fn scale_mono_m<const M: usize>(mut out: [f32; M], g: f32) -> [f32; M] {
    let mut m = 0_usize;
    while m < M {
        out[m] *= g;
        m += 1;
    }
    out
}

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
fn run_one_strip_stereo<B: GraphBackend, const M: usize>(
    slab: &mut SonaHotSlab<'_, B>,
    s: usize,
    highway: StripHighwayChunkStereo<'_, M>,
    p_car: &[B::Stereo8; M],
    mode: StripCoreMode,
    is_master4x: bool,
) -> [[f32; 2]; M] {
    let mut st = slab.strip_state(s).load_stereo8::<B>();
    let (out_s, b2_after) = {
        let cold = &slab.cold.as_slice()[0];
        let params = &cold.decoded_strip_params[s];
        let mut b2_opt = if is_master4x {
            Some(load_box2_stereo8::<B>(&cold.master_os.box2_stereo[s]))
        } else {
            None
        };
        let (out_s, _) = run_strip_v5_chunk_stereo8::<B::Stereo8, M>(
            highway,
            p_car,
            mode,
            &mut st,
            b2_opt.as_mut(),
            params,
        );
        (out_s, b2_opt)
    };
    slab.strip_state_mut(s).store_stereo8::<B>(&st);
    if let Some(b2) = b2_after {
        store_box2_stereo8::<B>(&mut slab.cold_mut().master_os.box2_stereo[s], &b2);
    }
    out_s
}

#[inline]
fn run_one_strip_mono<B: GraphBackend, const M: usize>(
    slab: &mut SonaHotSlab<'_, B>,
    s: usize,
    highway: StripHighwayChunkMono<'_, M>,
    p_car: &[B::Vec4; M],
    mode: StripCoreMode,
    is_master4x: bool,
) -> [f32; M] {
    let mut st = slab.strip_state(s).load_mono4::<B>();
    let (out_s, b2_after) = {
        let cold = &slab.cold.as_slice()[0];
        let params = &cold.decoded_strip_params[s];
        let mut b2_opt = if is_master4x {
            Some(load_box2_mono4::<B>(&cold.master_os.box2_mono[s]))
        } else {
            None
        };
        let (out_s, _) = run_strip_v5_chunk_mono4::<B::Vec4, M>(
            highway,
            p_car,
            mode,
            &mut st,
            b2_opt.as_mut(),
            params,
        );
        (out_s, b2_opt)
    };
    slab.strip_state_mut(s).store_mono4::<B>(&st);
    if let Some(b2) = b2_after {
        store_box2_mono4::<B>(&mut slab.cold_mut().master_os.box2_mono[s], &b2);
    }
    out_s
}

/// Runs active stereo strips across `M` core subsamples with lower-triangular Strip-Highway
/// `s_core_<t` (`Lite=0`, `Full=s_0`, `Pro=s_0+s_1`, `Ultra=s_0+s_1+(s_2+s_3)`) and tier-causal
/// `v_T <= t(s)`, capturing `causal_prefixes[0..3]` (`s_core_<=0..=2`) whenever requested.
#[inline]
pub(super) fn run_strips_stereo_m<B: GraphBackend, const M: usize>(
    slab: &mut SonaHotSlab<'_, B>,
    u_core: &[[f32; 2]; M],
    p_car: &[B::Stereo8; M],
    v_t_core: &[[[f32; 2]; M]; 4],
    mode: StripCoreMode,
    causal_prefix_mask: u8,
) -> ([[f32; 2]; M], [[[f32; 2]; M]; 3]) {
    let (active_strips, exec_mask, ramp_rem, ramp_from) = {
        let cold = slab.cold();
        (
            cold.active_strips,
            cold.active_strip_exec_mask,
            cold.tier_ramp_rem,
            cold.tier_ramp_from_strips as usize,
        )
    };
    let g_ramp = if ramp_rem > 0 {
        f32::from(TIER_UPSHIFT_RAMP_FRAMES - ramp_rem) * INV_64
    } else {
        1.0
    };
    let is_master4x = matches!(mode, StripCoreMode::Master4x);
    let zero_m = [[0.0_f32; 2]; M];
    let mut causal_prefixes = [[[0.0_f32; 2]; M]; 3];
    let mut cum_core;

    // Tier 0 (`Strip 0`): `s_core_<0 == 0`, accumulates `D_0` stereo-symmetric CIC envelope.
    {
        let mut st0 = slab.lite.strip0_state.load_stereo8::<B>();
        let hwy0 = StripHighwayChunkStereo {
            u_in: u_core,
            s_core_lt: &zero_m,
            v_t: &v_t_core[0],
        };
        let (out0, d0_sum, b2_after) = {
            let cold = &slab.cold.as_slice()[0];
            let params0 = &cold.decoded_strip_params[0];
            let mut b2_opt = if is_master4x {
                Some(load_box2_stereo8::<B>(&cold.master_os.box2_stereo[0]))
            } else {
                None
            };
            let (out0, d0_sum) = run_strip_v5_chunk_stereo8_d0_sum::<B::Stereo8, M>(
                hwy0,
                p_car,
                mode,
                &mut st0,
                b2_opt.as_mut(),
                params0,
            );
            (out0, d0_sum, b2_opt)
        };
        cum_core = out0;
        slab.lite.strip0_state.store_stereo8::<B>(&st0);
        if let Some(b2) = b2_after {
            store_box2_stereo8::<B>(&mut slab.cold_mut().master_os.box2_stereo[0], &b2);
        }
        let d0_arr = d0_sum.to_array();
        let cold = slab.cold_mut();
        for l in 0..4 {
            cold.d0_env_accum[l] += d0_arr[l];
        }
        cold.d0_env_sub_count = cold.d0_env_sub_count.wrapping_add(M as u32);
    }
    if (causal_prefix_mask & 0b001) != 0 {
        causal_prefixes[0] = cum_core;
    }

    // Tier 1 (`Strip 1`): reads frozen `s_core_<1 == s_core_<=0`.
    if active_strips >= 2 {
        let frozen_lt1 = cum_core;
        if (exec_mask & (1_u8 << 1)) != 0 {
            let hwy1 = StripHighwayChunkStereo {
                u_in: u_core,
                s_core_lt: &frozen_lt1,
                v_t: &v_t_core[1],
            };
            let raw1 = run_one_strip_stereo::<B, M>(slab, 1, hwy1, p_car, mode, is_master4x);
            let out1 = if ramp_rem > 0 && 1 >= ramp_from {
                scale_stereo_m(raw1, g_ramp)
            } else {
                raw1
            };
            for m in 0..M {
                cum_core[m][0] = frozen_lt1[m][0] + out1[m][0];
                cum_core[m][1] = frozen_lt1[m][1] + out1[m][1];
            }
        }
        if (causal_prefix_mask & 0b010) != 0 {
            causal_prefixes[1] = cum_core;
        }
    }

    // Tier 2 (`Strips 2..3`): both read frozen `s_core_<2 == s_core_<=1`; balanced `(s2 + s3)` sum!
    if active_strips >= 4 {
        let frozen_lt2 = cum_core;
        if (exec_mask & 0b0000_1100) != 0 {
            let hwy2 = StripHighwayChunkStereo {
                u_in: u_core,
                s_core_lt: &frozen_lt2,
                v_t: &v_t_core[2],
            };
            let out2 = if (exec_mask & (1_u8 << 2)) != 0 {
                let r = run_one_strip_stereo::<B, M>(slab, 2, hwy2, p_car, mode, is_master4x);
                if ramp_rem > 0 && 2 >= ramp_from {
                    scale_stereo_m(r, g_ramp)
                } else {
                    r
                }
            } else {
                zero_m
            };
            let out3 = if (exec_mask & (1_u8 << 3)) != 0 {
                let r = run_one_strip_stereo::<B, M>(slab, 3, hwy2, p_car, mode, is_master4x);
                if ramp_rem > 0 && 3 >= ramp_from {
                    scale_stereo_m(r, g_ramp)
                } else {
                    r
                }
            } else {
                zero_m
            };
            for m in 0..M {
                cum_core[m][0] = frozen_lt2[m][0] + (out2[m][0] + out3[m][0]);
                cum_core[m][1] = frozen_lt2[m][1] + (out2[m][1] + out3[m][1]);
            }
        }
        if (causal_prefix_mask & 0b100) != 0 {
            causal_prefixes[2] = cum_core;
        }
    }

    // Tier 3 (`Strips 4..7`): all 4 read frozen `s_core_<3 == s_core_<=2`; balanced `((s4+s5)+(s6+s7))`!
    if active_strips >= 8 && (exec_mask & 0b1111_0000) != 0 {
        let frozen_lt3 = cum_core;
        let hwy3 = StripHighwayChunkStereo {
            u_in: u_core,
            s_core_lt: &frozen_lt3,
            v_t: &v_t_core[3],
        };
        let ramp_t3 = ramp_rem > 0 && 4 >= ramp_from;
        let mut run_s = |s: usize| -> [[f32; 2]; M] {
            if (exec_mask & (1_u8 << s)) != 0 {
                let r = run_one_strip_stereo::<B, M>(slab, s, hwy3, p_car, mode, is_master4x);
                if ramp_t3 {
                    scale_stereo_m(r, g_ramp)
                } else {
                    r
                }
            } else {
                zero_m
            }
        };
        let out4 = run_s(4);
        let out5 = run_s(5);
        let out6 = run_s(6);
        let out7 = run_s(7);
        for m in 0..M {
            let pair45_l = out4[m][0] + out5[m][0];
            let pair67_l = out6[m][0] + out7[m][0];
            let pair45_r = out4[m][1] + out5[m][1];
            let pair67_r = out6[m][1] + out7[m][1];
            cum_core[m][0] = frozen_lt3[m][0] + (pair45_l + pair67_l);
            cum_core[m][1] = frozen_lt3[m][1] + (pair45_r + pair67_r);
        }
    }

    (cum_core, causal_prefixes)
}

/// `1 -> 1` mono fast-path twin of [`run_strips_stereo_m`] (`0-ULP` parity with centered stereo,
/// `REQ-7.4`; invoked strictly when `vt_tier_active_mask == 0`).
#[inline]
pub(super) fn run_strips_mono_m<B: GraphBackend, const M: usize>(
    slab: &mut SonaHotSlab<'_, B>,
    u_core: &[f32; M],
    p_car: &[B::Vec4; M],
    mode: StripCoreMode,
    causal_prefix_mask: u8,
) -> ([f32; M], [[f32; M]; 3]) {
    let (active_strips, exec_mask, ramp_rem, ramp_from) = {
        let cold = slab.cold();
        (
            cold.active_strips,
            cold.active_strip_exec_mask,
            cold.tier_ramp_rem,
            cold.tier_ramp_from_strips as usize,
        )
    };
    let g_ramp = if ramp_rem > 0 {
        f32::from(TIER_UPSHIFT_RAMP_FRAMES - ramp_rem) * INV_64
    } else {
        1.0
    };
    let is_master4x = matches!(mode, StripCoreMode::Master4x);
    let zero_m = [0.0_f32; M];
    let mut causal_prefixes = [[0.0_f32; M]; 3];
    let mut cum_core;

    {
        let mut st0 = slab.lite.strip0_state.load_mono4::<B>();
        let hwy0 = StripHighwayChunkMono {
            u_in: u_core,
            s_core_lt: &zero_m,
            v_t: &zero_m,
        };
        let (out0, d0_sum, b2_after) = {
            let cold = &slab.cold.as_slice()[0];
            let params0 = &cold.decoded_strip_params[0];
            let mut b2_opt = if is_master4x {
                Some(load_box2_mono4::<B>(&cold.master_os.box2_mono[0]))
            } else {
                None
            };
            let (out0, d0_sum) = run_strip_v5_chunk_mono4_d0_sum::<B::Vec4, M>(
                hwy0,
                p_car,
                mode,
                &mut st0,
                b2_opt.as_mut(),
                params0,
            );
            (out0, d0_sum, b2_opt)
        };
        cum_core = out0;
        slab.lite.strip0_state.store_mono4::<B>(&st0);
        if let Some(b2) = b2_after {
            store_box2_mono4::<B>(&mut slab.cold_mut().master_os.box2_mono[0], &b2);
        }
        let d0_arr = d0_sum.to_array();
        let cold = slab.cold_mut();
        for l in 0..4 {
            cold.d0_env_accum[l] += d0_arr[l];
        }
        cold.d0_env_sub_count = cold.d0_env_sub_count.wrapping_add(M as u32);
    }
    if (causal_prefix_mask & 0b001) != 0 {
        causal_prefixes[0] = cum_core;
    }

    if active_strips >= 2 {
        let frozen_lt1 = cum_core;
        if (exec_mask & (1_u8 << 1)) != 0 {
            let hwy1 = StripHighwayChunkMono {
                u_in: u_core,
                s_core_lt: &frozen_lt1,
                v_t: &zero_m,
            };
            let raw1 = run_one_strip_mono::<B, M>(slab, 1, hwy1, p_car, mode, is_master4x);
            let out1 = if ramp_rem > 0 && 1 >= ramp_from {
                scale_mono_m(raw1, g_ramp)
            } else {
                raw1
            };
            for m in 0..M {
                cum_core[m] = frozen_lt1[m] + out1[m];
            }
        }
        if (causal_prefix_mask & 0b010) != 0 {
            causal_prefixes[1] = cum_core;
        }
    }

    if active_strips >= 4 {
        let frozen_lt2 = cum_core;
        if (exec_mask & 0b0000_1100) != 0 {
            let hwy2 = StripHighwayChunkMono {
                u_in: u_core,
                s_core_lt: &frozen_lt2,
                v_t: &zero_m,
            };
            let out2 = if (exec_mask & (1_u8 << 2)) != 0 {
                let r = run_one_strip_mono::<B, M>(slab, 2, hwy2, p_car, mode, is_master4x);
                if ramp_rem > 0 && 2 >= ramp_from {
                    scale_mono_m(r, g_ramp)
                } else {
                    r
                }
            } else {
                zero_m
            };
            let out3 = if (exec_mask & (1_u8 << 3)) != 0 {
                let r = run_one_strip_mono::<B, M>(slab, 3, hwy2, p_car, mode, is_master4x);
                if ramp_rem > 0 && 3 >= ramp_from {
                    scale_mono_m(r, g_ramp)
                } else {
                    r
                }
            } else {
                zero_m
            };
            for m in 0..M {
                cum_core[m] = frozen_lt2[m] + (out2[m] + out3[m]);
            }
        }
        if (causal_prefix_mask & 0b100) != 0 {
            causal_prefixes[2] = cum_core;
        }
    }

    if active_strips >= 8 && (exec_mask & 0b1111_0000) != 0 {
        let frozen_lt3 = cum_core;
        let hwy3 = StripHighwayChunkMono {
            u_in: u_core,
            s_core_lt: &frozen_lt3,
            v_t: &zero_m,
        };
        let ramp_t3 = ramp_rem > 0 && 4 >= ramp_from;
        let mut run_s = |s: usize| -> [f32; M] {
            if (exec_mask & (1_u8 << s)) != 0 {
                let r = run_one_strip_mono::<B, M>(slab, s, hwy3, p_car, mode, is_master4x);
                if ramp_t3 { scale_mono_m(r, g_ramp) } else { r }
            } else {
                zero_m
            }
        };
        let out4 = run_s(4);
        let out5 = run_s(5);
        let out6 = run_s(6);
        let out7 = run_s(7);
        for m in 0..M {
            cum_core[m] = frozen_lt3[m] + ((out4[m] + out5[m]) + (out6[m] + out7[m]));
        }
    }

    (cum_core, causal_prefixes)
}
