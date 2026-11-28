//! Microchunk input preparation (`Op-T` crossbar taps, `Op-N[Pre] v4`, `OS2X`, native `Op-P v4`,
//! `Q0.32` carrier projection) and end-of-frame `Op-T` tank finalization (`#![no_std]`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use dnam_kernels::{
    CarrierBasisWeightsVec4, OpNPreV4Hoisted, StereoAnalyticQuadrature, StereoCarrierRotorVec4,
    T1PlusParams, eval_carrier_3basis_stereo_vec4,
};

use crate::control::bus::laws::eval_crossbar_wet_scale;
use crate::graph::GraphBackend;
use crate::graph::oversample::RenderMode;
use crate::graph::transport::{QuadTopRead, TRANSPORT_MAX_QUADS};
use crate::math::SimdVec4;
use crate::types::VmError;

use super::super::super::layout::{
    CrossbarFrame, FLAG_CROSSBAR_ACTIVE, SonaHotSlab, refresh_core_static_cache,
};
use super::super::core_step::{
    advance_master_ctrl_delay_if_chunk_start, step_op_p_chunk_2x,
    step_op_p_core_with_params_opt_record,
};
use super::super::step_transport_end_via_slab_with_telem;
use super::super::telemetry::{BlockTelemetry, finalize_frame_output_with_telem};

#[derive(Clone, Copy)]
struct CrossbarSubParams<V: dnam_kernels::KernelVec4> {
    active: bool,
    cos_st: V,
    sin_st: V,
    carrier_w: CarrierBasisWeightsVec4<V>,
    op_p_gain: f32,
}

pub(in super::super) struct PreparedMicrochunkInputs<V: SimdVec4> {
    pub num_sub: usize,
    pub m_core: usize,
    pub is_master: bool,
    pub crossbar_active: bool,
    pub u_sub: [(f32, f32); 16],
    pub crossbar_sub: [CrossbarFrame<V>; 16],
}

impl<V: SimdVec4> PreparedMicrochunkInputs<V> {
    #[inline(always)]
    pub(in super::super) fn empty() -> Self {
        let empty_cb = CrossbarFrame {
            active: false,
            op_p_vec: V::zero(),
            car_l: V::zero(),
            car_r: V::zero(),
        };
        Self {
            num_sub: 0,
            m_core: 0,
            is_master: false,
            crossbar_active: false,
            u_sub: [(0.0, 0.0); 16],
            crossbar_sub: [empty_cb; 16],
        }
    }
}

#[inline(always)]
fn build_crossbar_sub<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    cb_params: &CrossbarSubParams<B::Vec4>,
    iq_sub: [f32; 4],
    feat_sub: [f32; 4],
) -> CrossbarFrame<B::Vec4> {
    if cb_params.active {
        let (cos_l, sin_l) = slab.lite.phasors.step_quadrature_vec4::<B::Vec4>();
        let rotor = StereoCarrierRotorVec4::from_left_and_offset(
            cos_l,
            sin_l,
            cb_params.cos_st,
            cb_params.sin_st,
        );
        let quad = StereoAnalyticQuadrature {
            i_l: iq_sub[0],
            q_l: iq_sub[1],
            i_r: iq_sub[2],
            q_r: iq_sub[3],
        };
        let (car_l, car_r) =
            eval_carrier_3basis_stereo_vec4(&quad, &rotor, &cb_params.carrier_w, 1.0);
        CrossbarFrame {
            active: true,
            op_p_vec: B::Vec4::load(&feat_sub).mul(B::Vec4::splat(cb_params.op_p_gain)),
            car_l,
            car_r,
        }
    } else {
        slab.lite.phasors.advance();
        CrossbarFrame {
            active: false,
            op_p_vec: B::Vec4::zero(),
            car_l: B::Vec4::zero(),
            car_r: B::Vec4::zero(),
        }
    }
}

#[inline(always)]
fn eval_op_t_tap_frame(
    reads: &[QuadTopRead; TRANSPORT_MAX_QUADS],
    opt_lines: usize,
    opt_l: &[f32; 16],
    opt_r: &[f32; 16],
    op_t_gain: f32,
) -> (f32, f32) {
    if opt_lines == 0 {
        (0.0, 0.0)
    } else {
        let mut al = 0.0_f32;
        let mut ar = 0.0_f32;
        for idx in 0..opt_lines {
            let v = reads[idx >> 2].cb_v_read[idx & 3];
            al += v * opt_l[idx];
            ar += v * opt_r[idx];
        }
        (op_t_gain * al, op_t_gain * ar)
    }
}

struct ColdPrepStaticParams<'a, V: dnam_kernels::KernelVec4> {
    cb_params: &'a CrossbarSubParams<V>,
    op_n_hoisted: &'a OpNPreV4Hoisted,
    t1_params_clamped: &'a T1PlusParams,
    opt_lines: usize,
    opt_l: &'a [f32; 16],
    opt_r: &'a [f32; 16],
    op_t_gain: f32,
}

#[cold]
#[inline(never)]
fn prepare_microchunk_cold_modes<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    reads_4: &[[QuadTopRead; TRANSPORT_MAX_QUADS]; 4],
    u_sense_lr: &[[f32; 2]; 4],
    inputs: &mut PreparedMicrochunkInputs<B::Vec4>,
    tel: &mut BlockTelemetry,
    params: &ColdPrepStaticParams<'_, B::Vec4>,
) {
    let m_core = inputs.m_core;
    let is_master = inputs.is_master;
    for f in 0..4 {
        let (t_cb_l, t_cb_r) = eval_op_t_tap_frame(
            &reads_4[f],
            params.opt_lines,
            params.opt_l,
            params.opt_r,
            params.op_t_gain,
        );
        let (s0_l, s0_r) = (u_sense_lr[f][0] + t_cb_l, u_sense_lr[f][1] + t_cb_r);
        let (ux_l, ux_r) = slab
            .lite
            .op_n_pre
            .step_stereo(s0_l, s0_r, params.op_n_hoisted);
        if f == 3 {
            tel.last_in = [ux_l, ux_r];
        }
        match (is_master, m_core) {
            (true, 2) => {
                let up = slab.cold_mut().master_os.upsample_1x_to_2x(ux_l, ux_r);
                let s0 = 2 * f;
                for (sub, &u_pair) in up.iter().enumerate() {
                    inputs.u_sub[s0 + sub] = (u_pair[0], u_pair[1]);
                    let (iq, ft) = step_op_p_core_with_params_opt_record(
                        slab,
                        u_pair[0],
                        u_pair[1],
                        params.t1_params_clamped,
                        f == 3,
                    );
                    if f == 3 && sub == 1 {
                        tel.last_op_p_iq_lr = iq;
                        tel.last_op_p_feat = ft;
                    }
                    inputs.crossbar_sub[s0 + sub] =
                        build_crossbar_sub::<B>(slab, params.cb_params, iq, ft);
                }
            }
            (true, 4) => {
                let up = slab.cold_mut().master_os.upsample_1x_to_4x(ux_l, ux_r);
                let s0 = 4 * f;
                for (sub, &u_pair) in up.iter().enumerate() {
                    inputs.u_sub[s0 + sub] = (u_pair[0], u_pair[1]);
                    let (iq, ft) = step_op_p_core_with_params_opt_record(
                        slab,
                        u_pair[0],
                        u_pair[1],
                        params.t1_params_clamped,
                        f == 3 && sub >= 2,
                    );
                    if f == 3 && sub == 3 {
                        tel.last_op_p_iq_lr = iq;
                        tel.last_op_p_feat = ft;
                    }
                    inputs.crossbar_sub[s0 + sub] =
                        build_crossbar_sub::<B>(slab, params.cb_params, iq, ft);
                }
            }
            _ => {
                inputs.u_sub[f] = (ux_l, ux_r);
                let (iq, ft) = step_op_p_core_with_params_opt_record(
                    slab,
                    ux_l,
                    ux_r,
                    params.t1_params_clamped,
                    f >= 2,
                );
                if f == 3 {
                    tel.last_op_p_iq_lr = iq;
                    tel.last_op_p_feat = ft;
                }
                inputs.crossbar_sub[f] = build_crossbar_sub::<B>(slab, params.cb_params, iq, ft);
            }
        }
    }
}

/// Executes 4 frames of `Op-T` crossbar taps, `Op-N[Pre] v4`, optional `OS2X` upsample, native
/// `f_{s,core}` `Op-P v4`, and `Q0.32` carrier projection (`S = 4` or `8`), updating
/// `tel.last_op_p_*` and `tel.last_in`.
#[cfg_attr(feature = "profile-stages", inline(never))]
#[cfg_attr(not(feature = "profile-stages"), inline(always))]
pub(in super::super) fn prepare_microchunk_crossbar_and_u_sub<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    reads_4: &[[QuadTopRead; TRANSPORT_MAX_QUADS]; 4],
    u_sense_lr: &[[f32; 2]; 4],
    inputs: &mut PreparedMicrochunkInputs<B::Vec4>,
    tel: &mut BlockTelemetry,
) {
    let (m_core, is_master) = {
        let cold = slab.cold();
        (
            cold.zoh.m_core,
            matches!(cold.render_mode, RenderMode::Master),
        )
    };
    if is_master && m_core == 4 {
        advance_master_ctrl_delay_if_chunk_start(slab);
    }
    if !slab.cold().core_cache.valid_static {
        refresh_core_static_cache(slab);
    }
    let crossbar_active = (slab.lite.flags & FLAG_CROSSBAR_ACTIVE) != 0;
    let cold = slab.cold();
    let wet_scale_1x = eval_crossbar_wet_scale(cold.latched_stage_params[15]);
    let op_p_gain = cold.base_op_p_gain;
    let op_t_gain = cold.base_op_t_gain * wet_scale_1x;
    let op_n_hoisted = cold.op_n_pre_hoisted;
    let t1_params_clamped = cold.t1_plus_params.clamped();

    let cb_params = if crossbar_active {
        let cache = &cold.core_cache;
        CrossbarSubParams {
            active: true,
            cos_st: cache.crossbar_st_cos,
            sin_st: cache.crossbar_st_sin,
            carrier_w: CarrierBasisWeightsVec4 {
                w0: cache.crossbar_carrier_w[0],
                w1: cache.crossbar_carrier_w[1],
                w2: cache.crossbar_carrier_w[2],
            },
            op_p_gain,
        }
    } else {
        let z = B::Vec4::zero();
        CrossbarSubParams {
            active: false,
            cos_st: z,
            sin_st: z,
            carrier_w: CarrierBasisWeightsVec4 {
                w0: z,
                w1: z,
                w2: z,
            },
            op_p_gain,
        }
    };

    let opt_lines = if op_t_gain != 0.0 {
        cold.active_transport_quads.min(TRANSPORT_MAX_QUADS) * 4
    } else {
        0
    };
    let (opt_l, opt_r) = if opt_lines > 0 {
        (cold.core_cache.opt_l, cold.core_cache.opt_r)
    } else {
        ([0.0; 16], [0.0; 16])
    };

    inputs.num_sub = 4 * m_core;
    inputs.m_core = m_core;
    inputs.is_master = is_master;
    inputs.crossbar_active = crossbar_active;

    if !is_master && m_core == 2 {
        for f in 0..4 {
            let (t_cb_l, t_cb_r) =
                eval_op_t_tap_frame(&reads_4[f], opt_lines, &opt_l, &opt_r, op_t_gain);
            let (s0_l, s0_r) = (u_sense_lr[f][0] + t_cb_l, u_sense_lr[f][1] + t_cb_r);
            let (ux_l, ux_r) = slab.lite.op_n_pre.step_stereo(s0_l, s0_r, &op_n_hoisted);
            if f == 3 {
                tel.last_in = [ux_l, ux_r];
            }
            let up = slab.lite.live_os.upsample_stereo(ux_l, ux_r);
            inputs.u_sub[2 * f] = (up[0][0], up[0][1]);
            inputs.u_sub[2 * f + 1] = (up[1][0], up[1][1]);
        }
        let mut iq_8 = [[0.0_f32; 4]; 8];
        let mut feat_8 = [[0.0_f32; 4]; 8];
        step_op_p_chunk_2x(
            slab,
            &inputs.u_sub,
            &t1_params_clamped,
            &mut iq_8,
            &mut feat_8,
        );
        tel.last_op_p_iq_lr = iq_8[7];
        tel.last_op_p_feat = feat_8[7];
        if crossbar_active {
            for s in 0..8 {
                inputs.crossbar_sub[s] =
                    build_crossbar_sub::<B>(slab, &cb_params, iq_8[s], feat_8[s]);
            }
        } else {
            for l in 0..4 {
                slab.lite.phasors.phase[l] = slab.lite.phasors.phase[l]
                    .wrapping_add(slab.lite.phasors.inc[l].wrapping_mul(8));
            }
        }
        return;
    }

    let cold_params = ColdPrepStaticParams {
        cb_params: &cb_params,
        op_n_hoisted: &op_n_hoisted,
        t1_params_clamped: &t1_params_clamped,
        opt_lines,
        opt_l: &opt_l,
        opt_r: &opt_r,
        op_t_gain,
    };
    prepare_microchunk_cold_modes(slab, reads_4, u_sense_lr, inputs, tel, &cold_params);
}

/// Runs 4 frames of `Op-T` end-of-frame writes and `finalize_frame_output_with_telem`, advancing
/// `sample_tick` once by `4`.
#[cfg_attr(feature = "profile-stages", inline(never))]
#[cfg_attr(not(feature = "profile-stages"), inline(always))]
pub(in super::super) fn finish_transport_and_output_chunk4<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    reads_4: &[[QuadTopRead; TRANSPORT_MAX_QUADS]; 4],
    dir_lr: &[[f32; 2]; 4],
    conv_lr: &[[f32; 2]; 4],
    out_l: &mut [f32],
    out_r: &mut [f32],
    tel: &mut BlockTelemetry,
) -> Result<(), VmError> {
    for f in 0..4 {
        let x_tank = (dir_lr[f][0] + conv_lr[f][0], dir_lr[f][1] + conv_lr[f][1]);
        let end = step_transport_end_via_slab_with_telem(slab, &reads_4[f], x_tank, tel)?;
        let (ol, or) = finalize_frame_output_with_telem(
            end.tank_lr.0,
            end.tank_lr.1,
            end.core_lr,
            end.wet_lr,
            tel,
        );
        out_l[f] = ol;
        out_r[f] = or;
    }
    slab.lite.sample_tick = slab.lite.sample_tick.wrapping_add(4);
    Ok(())
}
