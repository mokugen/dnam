//! Grouped `AFARS` target hoist helpers for `D_0..D_3` ZOH ballistics, Strip-Highway gains,
//! `1x` `T` damped reflections, `Pooled Q`, `Op-T` quads, and `0-ULP` base restoration
//! (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `0 FDIV`/`0 FSQRT`/`0 libm`, `ADR-0030`).

#![forbid(unsafe_code)]

use core::f32::consts::{LOG2_E, PI, TAU};

use dnam_kernels::{
    MAX_PARALRU_R_F32, OP_N_PRE_MAX_BETA_Q, OP_N_PRE_V4_MAX_ZOH_HOLD_DEPTH, OpNPreV4Hoisted,
    SONA_V5_CELLS_PER_STRIP, SONA_V5_MAX_STRIPS,
};

use crate::bin::{
    AFARS_MAX_TARGETS, AfarsTargetKind, OpTQuadParam, PooledQParam, ReflTapParam, StripDParam,
    T_REFL_BANK_TAPS,
};
use crate::control::bus::laws::{
    eval_d0_front_vca_log_bias_slot30, eval_op_t_refl_gain_mod, eval_phasor_inc_core_multirate_q32,
    eval_phasor_inc_vm_q32, eval_slot31_stereo_am_gains,
};
use crate::graph::GraphBackend;
use crate::graph::t_reflections::TransportReflDecodedCold;
use crate::graph::transport::{
    QuadCtrlRoute, TRANSPORT_MAX_QUADS, TransportModSlots, latch_quad_nonslew_targets,
};
use crate::math::{
    clamp_finite_f32, exp2_clamped24_f32, exp2_signed_oct_f32, f32_to_fp16, fp16_to_f32,
    rcp_nr6_f64,
};

use super::super::hot_tiers::MAX_T_REFL_BANKS;
use super::super::layout::SonaHotSlab;
use super::super::strip_hot::{
    apply_strip_d_tau_cached, apply_strip_gain_and_highway_cached, reset_strip_hot_to_bases,
};

const T_REFL_MAX_GAIN: f32 = 8.0;

pub(super) fn restore_all_hot_params_to_bases<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    f_s_core: f64,
    inv_f_s_core: f64,
) {
    let one_fp16 = f32_to_fp16(1.0);
    let active_strips = slab.cold().active_strips.min(SONA_V5_MAX_STRIPS);
    let active_refl = slab.cold().active_refl_banks.min(MAX_T_REFL_BANKS);
    slab.lite.g_di_lr = slab.cold().base_g_di_lr;
    slab.lite.slot31_lr_gain_fp16 = [one_fp16; 2];
    slab.lite.t_refl_gain_eff_fp16 = one_fp16;
    slab.lite.d0_front.latch_slot30_bias_oct(0.0);

    {
        let [p0, p1] = &mut slab.pro_delta.strips_pro_params;
        let [u0, u1, u2, u3] = &mut slab.ultra_delta.strips_ultra_params;
        let hots = [
            &mut slab.lite.strip0_params,
            &mut slab.full_delta.strip1_params,
            p0,
            p1,
            u0,
            u1,
            u2,
            u3,
        ];
        let cold = &mut slab.cold.as_mut_slice()[0];
        for s in 0..active_strips {
            reset_strip_hot_to_bases(
                &mut *hots[s],
                &mut cold.strip_meta[s],
                f_s_core,
                inv_f_s_core,
            );
            cold.decoded_strip_params[s] =
                hots[s].decode_to_kernel_params::<B>(&cold.strip_meta[s]);
        }
        cold.latched_quad_psi = [0.0; TRANSPORT_MAX_QUADS];
        cold.latched_phasor_rate_oct = 0.0;
        cold.latched_quad_slots = [TransportModSlots::default(); TRANSPORT_MAX_QUADS];
        cold.latched_quad_routes = [QuadCtrlRoute::default(); TRANSPORT_MAX_QUADS];
    }

    for b in 0..active_refl {
        let (rw, base_poles) = {
            let c = slab.cold();
            (c.wire_refl_banks[b], c.base_refl_damp_pole_fp16[b])
        };
        let bank = slab.t_refl_bank_mut(b);
        for tap in 0..T_REFL_BANK_TAPS {
            if bank.delay_samples_host[tap] >= 1.0 {
                bank.gain_l_fp16[tap] = f32_to_fp16(clamp_finite_f32(
                    rw.gain_l_f32[tap].get(),
                    -T_REFL_MAX_GAIN,
                    T_REFL_MAX_GAIN,
                    0.0,
                ));
                bank.gain_r_fp16[tap] = f32_to_fp16(clamp_finite_f32(
                    rw.gain_r_f32[tap].get(),
                    -T_REFL_MAX_GAIN,
                    T_REFL_MAX_GAIN,
                    0.0,
                ));
                bank.damp_pole_fp16[tap] = base_poles[tap];
            }
        }
        let dec = TransportReflDecodedCold::from_hot::<B>(bank);
        slab.cold_mut().refl_decoded[b] = dec;
    }
}

pub(super) fn apply_dirty_strip_taus_and_gains<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    n_active: usize,
    tau_dirty_strips: u8,
    gain_hwy_dirty_strips: u8,
    inv_f_s_core_f32: f32,
) {
    let [p0, p1] = &mut slab.pro_delta.strips_pro_params;
    let [u0, u1, u2, u3] = &mut slab.ultra_delta.strips_ultra_params;
    let hots = [
        &mut slab.lite.strip0_params,
        &mut slab.full_delta.strip1_params,
        p0,
        p1,
        u0,
        u1,
        u2,
        u3,
    ];
    let cold = &mut slab.cold.as_mut_slice()[0];
    let active_strips = cold.active_strips.min(SONA_V5_MAX_STRIPS);

    if tau_dirty_strips != 0 {
        for s in 0..active_strips {
            if (tau_dirty_strips & (1_u8 << s)) == 0 {
                continue;
            }
            let mut atk = [[0.0_f32; 4]; SONA_V5_CELLS_PER_STRIP];
            let mut rel = [[0.0_f32; 4]; SONA_V5_CELLS_PER_STRIP];
            let mut cell_mask = 0_u16;
            for slot in 0..n_active {
                if let Some(AfarsTargetKind::StripD {
                    strip,
                    cell,
                    lane,
                    param,
                }) = cold.latched_target_kinds[slot]
                {
                    if usize::from(strip) != s {
                        continue;
                    }
                    let c = usize::from(cell);
                    let l = usize::from(lane);
                    if c < SONA_V5_CELLS_PER_STRIP && l < 4 {
                        match param {
                            StripDParam::Log2TauAtk => {
                                atk[c][l] = cold.latched_target_deltas[slot];
                                cell_mask |= 1_u16 << (c * 4 + l);
                            }
                            StripDParam::Log2TauRel => {
                                rel[c][l] = cold.latched_target_deltas[slot];
                                cell_mask |= 1_u16 << (c * 4 + l);
                            }
                            _ => {}
                        }
                    }
                }
            }
            for c in 0..SONA_V5_CELLS_PER_STRIP {
                for l in 0..4 {
                    if (cell_mask & (1_u16 << (c * 4 + l))) != 0 {
                        apply_strip_d_tau_cached::<B>(
                            &mut *hots[s],
                            &mut cold.decoded_strip_params[s],
                            &mut cold.strip_meta[s],
                            c,
                            l,
                            atk[c][l],
                            rel[c][l],
                            inv_f_s_core_f32,
                        );
                    }
                }
            }
        }
    }

    if gain_hwy_dirty_strips != 0 {
        let mut global_hwy = 0.0_f32;
        let mut global_vt = 0.0_f32;
        let mut log2_g = [0.0_f32; SONA_V5_MAX_STRIPS];
        let mut strip_hwy = [0.0_f32; SONA_V5_MAX_STRIPS];
        let mut strip_vt = [0.0_f32; SONA_V5_MAX_STRIPS];
        for slot in 0..n_active {
            let d = cold.latched_target_deltas[slot];
            match cold.latched_target_kinds[slot] {
                Some(AfarsTargetKind::StripLog2Gain { strip }) => {
                    let s = usize::from(strip);
                    if s < active_strips {
                        log2_g[s] = d;
                    }
                }
                Some(AfarsTargetKind::StripHighwayIntertier { strip }) => {
                    let s = usize::from(strip);
                    if s < active_strips {
                        strip_hwy[s] = d;
                    }
                }
                Some(AfarsTargetKind::StripHighwayVtReturn { strip }) => {
                    let s = usize::from(strip);
                    if s < active_strips {
                        strip_vt[s] = d;
                    }
                }
                Some(AfarsTargetKind::GlobalHighwayIntertier) => global_hwy = d,
                Some(AfarsTargetKind::GlobalHighwayVtReturn) => global_vt = d,
                _ => {}
            }
        }
        for s in 0..active_strips {
            if (gain_hwy_dirty_strips & (1_u8 << s)) != 0 {
                apply_strip_gain_and_highway_cached::<B>(
                    &mut *hots[s],
                    &mut cold.decoded_strip_params[s],
                    log2_g[s],
                    global_hwy + strip_hwy[s],
                    global_vt + strip_vt[s],
                );
            }
        }
    }
}

pub(super) fn apply_dirty_refl_banks<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    n_active: usize,
    refl_dirty_banks: u8,
) {
    let active_refl = slab.cold().active_refl_banks.min(MAX_T_REFL_BANKS);
    let inv_fs_vm_f32 = slab.cold().zoh.inv_f_s_vm() as f32;
    for b in 0..active_refl {
        if (refl_dirty_banks & (1_u8 << b)) == 0 {
            continue;
        }
        let mut bank_gain_oct = 0.0_f32;
        let mut gl_delta = [0.0_f32; T_REFL_BANK_TAPS];
        let mut gr_delta = [0.0_f32; T_REFL_BANK_TAPS];
        let mut damp_delta = [0.0_f32; T_REFL_BANK_TAPS];
        {
            let cold = slab.cold();
            for slot in 0..n_active {
                let d = cold.latched_target_deltas[slot];
                match cold.latched_target_kinds[slot] {
                    Some(AfarsTargetKind::ReflBankGain { bank }) if usize::from(bank) == b => {
                        bank_gain_oct = d;
                    }
                    Some(AfarsTargetKind::ReflTap { bank, tap, param })
                        if usize::from(bank) == b && usize::from(tap) < T_REFL_BANK_TAPS =>
                    {
                        let t = usize::from(tap);
                        match param {
                            ReflTapParam::GainL => gl_delta[t] = d,
                            ReflTapParam::GainR => gr_delta[t] = d,
                            ReflTapParam::DampLog2Fc => damp_delta[t] = d,
                        }
                    }
                    _ => {}
                }
            }
        }
        let bank_scale = exp2_signed_oct_f32(clamp_finite_f32(bank_gain_oct, -4.0, 4.0, 0.0));
        let (rw, base_fc, base_poles) = {
            let c = slab.cold();
            (
                c.wire_refl_banks[b],
                c.base_refl_damp_fc_hz[b],
                c.base_refl_damp_pole_fp16[b],
            )
        };
        let bank = slab.t_refl_bank_mut(b);
        for tap in 0..T_REFL_BANK_TAPS {
            if bank.delay_samples_host[tap] < 1.0 {
                continue;
            }
            let gl = clamp_finite_f32(
                (rw.gain_l_f32[tap].get() + gl_delta[tap]) * bank_scale,
                -T_REFL_MAX_GAIN,
                T_REFL_MAX_GAIN,
                0.0,
            );
            let gr = clamp_finite_f32(
                (rw.gain_r_f32[tap].get() + gr_delta[tap]) * bank_scale,
                -T_REFL_MAX_GAIN,
                T_REFL_MAX_GAIN,
                0.0,
            );
            bank.gain_l_fp16[tap] = f32_to_fp16(gl);
            bank.gain_r_fp16[tap] = f32_to_fp16(gr);

            let d_oct = clamp_finite_f32(damp_delta[tap], -4.0, 4.0, 0.0);
            if d_oct == 0.0 {
                bank.damp_pole_fp16[tap] = base_poles[tap];
            } else {
                let fc0 = if base_fc[tap] > 0.0 {
                    base_fc[tap]
                } else {
                    20_000.0
                };
                let fc_eff = (fc0 * exp2_signed_oct_f32(d_oct)).clamp(10.0, 384_000.0);
                let arg = (-LOG2_E * TAU * fc_eff * inv_fs_vm_f32).clamp(-24.0, 0.0);
                let p = exp2_clamped24_f32(arg).clamp(0.0, MAX_PARALRU_R_F32);
                bank.damp_pole_fp16[tap] = f32_to_fp16(p);
            }
        }
        let dec = TransportReflDecodedCold::from_hot::<B>(bank);
        slab.cold_mut().refl_decoded[b] = dec;
    }
}

pub(super) struct DirtyGlobalBusFlags {
    pub(super) q_dirty: bool,
    pub(super) global_refl_dirty: bool,
    pub(super) d0_bias_dirty: bool,
    pub(super) gdi_dirty: u8,
    pub(super) slot31_dirty: bool,
    pub(super) phasor_dirty: bool,
}

pub(super) fn apply_dirty_global_buses<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    n_active: usize,
    flags: DirtyGlobalBusFlags,
) {
    let DirtyGlobalBusFlags {
        q_dirty,
        global_refl_dirty,
        d0_bias_dirty,
        gdi_dirty,
        slot31_dirty,
        phasor_dirty,
    } = flags;
    let (mut q_gamma_d, mut q_zoh_d, mut q_beta_d) = (0.0_f32, 0.0_f32, 0.0_f32);
    let mut global_refl_d = 0.0_f32;
    let mut d0_bias_d = 0.0_f32;
    let mut gdi_d = [0.0_f32; 2];
    let mut s31_d = [0.0_f32; 2];
    let mut phasor_oct = 0.0_f32;

    {
        let cold = slab.cold();
        for slot in 0..n_active {
            let d = cold.latched_target_deltas[slot];
            match cold.latched_target_kinds[slot] {
                Some(AfarsTargetKind::PooledQ { param }) => match param {
                    PooledQParam::GammaBc => q_gamma_d = d,
                    PooledQParam::ZohHoldDepth => q_zoh_d = d,
                    PooledQParam::BetaQ => q_beta_d = d,
                },
                Some(AfarsTargetKind::GlobalReflGainMod) => global_refl_d = d,
                Some(AfarsTargetKind::D0SenseVcaLogBias) => d0_bias_d = d,
                Some(AfarsTargetKind::GDi { ch }) if ch < 2 => gdi_d[usize::from(ch)] = d,
                Some(AfarsTargetKind::Slot31 { ch }) if ch < 2 => s31_d[usize::from(ch)] = d,
                Some(AfarsTargetKind::PooledPPhasorRateOct) => phasor_oct = d,
                _ => {}
            }
        }
    }

    if q_dirty {
        let (wq, f_s_vm, rho_vm) = (
            slab.cold().wire_quantizer,
            slab.cold().zoh.f_s_vm,
            slab.cold().zoh.rho_vm as f32,
        );
        let base_gamma = clamp_finite_f32(wq.gamma_bc.get(), 0.0, 1.0, 0.0);
        let base_beta = clamp_finite_f32(fp16_to_f32(wq.beta_q_fp16.get()), 0.0, 16.0, 0.0);
        let base_kappa = clamp_finite_f32(fp16_to_f32(wq.kappa_h_fp16.get()), 0.0, 1.0, 0.0);
        let rate = clamp_finite_f32(wq.zoh_rate_hz.get(), 0.0, 384_000.0, 0.0);
        let base_zoh = if rate <= 0.0 {
            0.0
        } else {
            let ratio = (f64::from(rate) * rcp_nr6_f64(f_s_vm.max(44_100.0))) as f32;
            (1.0 - ratio.clamp(0.0, 1.0)).clamp(0.0, 1.0)
        };
        let gamma_bc = clamp_finite_f32(base_gamma + q_gamma_d, 0.0, 1.0, 0.0);
        let zoh_hold =
            clamp_finite_f32(base_zoh + q_zoh_d, 0.0, OP_N_PRE_V4_MAX_ZOH_HOLD_DEPTH, 0.0);
        let beta_q = clamp_finite_f32(base_beta + q_beta_d, 0.0, OP_N_PRE_MAX_BETA_Q, 0.0);
        let hoisted =
            OpNPreV4Hoisted::from_params(gamma_bc, zoh_hold, 0.0, beta_q, 0.5, base_kappa, rho_vm);
        slab.cold_mut().op_n_pre_hoisted = hoisted;
        slab.lite.pooled_q.state.apply_hoisted(&hoisted);
        slab.cold_mut().pooled_q_post.state.apply_hoisted(&hoisted);
    }

    if global_refl_dirty {
        slab.lite.t_refl_gain_eff_fp16 = f32_to_fp16(eval_op_t_refl_gain_mod(global_refl_d));
    }

    if d0_bias_dirty {
        slab.lite
            .d0_front
            .latch_slot30_bias_oct(eval_d0_front_vca_log_bias_slot30(d0_bias_d));
    }

    if gdi_dirty != 0 {
        let base_gdi = slab.cold().base_g_di_lr;
        for ch in 0..2 {
            if (gdi_dirty & (1_u8 << ch)) != 0 {
                slab.lite.g_di_lr[ch] =
                    clamp_finite_f32(base_gdi[ch] + gdi_d[ch], -16.0, 16.0, 0.0);
            }
        }
    }

    if slot31_dirty {
        let lr = eval_slot31_stereo_am_gains(s31_d);
        slab.lite.slot31_lr_gain_fp16 = [
            f32_to_fp16(clamp_finite_f32(lr[0], 0.0625, 16.0, 1.0)),
            f32_to_fp16(clamp_finite_f32(lr[1], 0.0625, 16.0, 1.0)),
        ];
    }

    if phasor_dirty {
        let (fs_vm, inv_fs_vm, base_f, m_core) = {
            let c = slab.cold_mut();
            c.latched_phasor_rate_oct = phasor_oct;
            (
                c.zoh.f_s_vm as f32,
                c.zoh.inv_f_s_vm(),
                c.base_phasor_freq_hz,
                c.zoh.m_core,
            )
        };
        let mut inc_core = [0_u32; 4];
        for (l, dst) in inc_core.iter_mut().enumerate() {
            let inc_vm = eval_phasor_inc_vm_q32(base_f[l], phasor_oct, fs_vm, inv_fs_vm);
            *dst = eval_phasor_inc_core_multirate_q32(inc_vm, m_core) as u32;
        }
        slab.lite.phasors.inc = inc_core;
    }
}

pub(super) fn refresh_latched_quad_psi<B: GraphBackend>(slab: &mut SonaHotSlab<'_, B>) {
    let cold = slab.cold_mut();
    let n_active = cold.latched_target_count.min(AFARS_MAX_TARGETS);
    let mut psi = [0.0_f32; TRANSPORT_MAX_QUADS];
    for slot in 0..n_active {
        if let Some(AfarsTargetKind::OpTQuad {
            quad,
            param: OpTQuadParam::FbPsi,
        }) = cold.latched_target_kinds[slot]
        {
            let q = usize::from(quad);
            if q < TRANSPORT_MAX_QUADS {
                psi[q] = clamp_finite_f32(cold.latched_target_deltas[slot], -PI, PI, 0.0);
            }
        }
    }
    cold.latched_quad_psi = psi;
}

pub(super) fn apply_dirty_transport_quads<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    n_active: usize,
    quad_dirty: u8,
) {
    let active_q = slab.cold().active_transport_quads.min(TRANSPORT_MAX_QUADS);
    let mut slots_all = [TransportModSlots::default(); TRANSPORT_MAX_QUADS];
    let mut routes_all = [QuadCtrlRoute::default(); TRANSPORT_MAX_QUADS];
    {
        let cold = slab.cold();
        for slot in 0..n_active {
            if let Some(AfarsTargetKind::OpTQuad { quad, param }) = cold.latched_target_kinds[slot]
            {
                let q = usize::from(quad);
                if q >= active_q || (quad_dirty & (1_u8 << q)) == 0 {
                    continue;
                }
                let d = cold.latched_target_deltas[slot];
                let s = &mut slots_all[q];
                let r = &mut routes_all[q];
                match param {
                    OpTQuadParam::DelayOct => s.op_t_delay_scale_oct = d,
                    OpTQuadParam::DelaySamp => s.tank_delay_mod = d,
                    OpTQuadParam::GLoop => s.tank_gain_mod = d,
                    OpTQuadParam::FbPsi => s.tank_psi_delta = d,
                    OpTQuadParam::WetScale => s.crossbar_wet_mod = d,
                    OpTQuadParam::FreezeMix => s.op_t_freeze_mix_delta = d,
                    OpTQuadParam::RampRateHz => s.op_t_ramp_rate_hz_delta = d,
                    OpTQuadParam::LfoRateHz => s.op_t_lfo_rate_hz_delta = d,
                    OpTQuadParam::LfoDepthOct => s.op_t_lfo_depth_scale = d,
                    OpTQuadParam::DampPole => s.op_t_damp_pole_delta = d,
                    OpTQuadParam::InputGainOct => s.op_t_input_gain_mod = d,
                    OpTQuadParam::WindowDepth => s.op_t_window_depth_delta = d,
                    OpTQuadParam::AllpassG => s.op_t_allpass_g_delta = d,
                    OpTQuadParam::RampSpanOct => {
                        r.ramp_span_scale =
                            exp2_signed_oct_f32(clamp_finite_f32(d, -4.0, 4.0, 0.0));
                    }
                    OpTQuadParam::MTap(lane) if lane < 4 => {
                        r.m_tap_delta[usize::from(lane)] = d;
                    }
                    OpTQuadParam::MTap(_) => {}
                }
            }
        }
    }

    for q in 0..active_q {
        if (quad_dirty & (1_u8 << q)) == 0 {
            continue;
        }
        let mut quad = *slab.transport_quad_hot(q);
        {
            let cold = slab.cold_mut();
            cold.latched_quad_slots[q] = slots_all[q];
            cold.latched_quad_routes[q] = routes_all[q];
            let (ext, sch, meta, eff, rt) = (
                cold.transport_ext.get_mut(q),
                cold.transport_schroeder.get_mut(q),
                &cold.transport_quad_meta[q],
                &mut cold.transport_quad_eff[q],
                &mut cold.transport_quad_runtime[q],
            );
            latch_quad_nonslew_targets(
                &mut quad,
                meta,
                &slots_all[q],
                &routes_all[q],
                (ext, sch),
                eff,
                rt,
            );
        }
        *slab.transport_quad_hot_mut(q) = quad;
    }
}
