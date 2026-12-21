//! Real-time Layer 0 `SONA v5.0` DSP graph, [`GraphBackend`] trait across all 8 SIMD ISA targets,
//! and cache-locked L1D [`SonaHotSlab`] (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`,
//! `0 FDIV`, `0 FSQRT`, `ADR-0030`).
//!
//! Organizes continuous-time [`zoh`], `HB31_LIVE` / `Master` [`oversample`], front-end `D_0`
//! [`d0_front`], Stage-Addressable Pooled `{P, Q}` [`pooled_bus`], unified `1x` `T` damped
//! reflections [`t_reflections`], multi-quad orthogonal [`transport`], and prefix-nested [`slab`]
//! (`ref[arch.pillars.universal-black-box]`, `ref[dsp.router.signal-flow]`).

pub mod d0_front;
pub mod ir_resample;
pub mod oversample;
pub mod pooled_bus;
pub mod slab;
pub mod t_reflections;
pub mod transport;
pub mod zoh;

pub use d0_front::{D0_FRONT_HOT_BYTES, D0FrontHot};
pub use ir_resample::{
    GAIN_BOUNDED_FIRST_TAP_64_BITS, KAISER_BETA_F64, KAISER_HALF_WIDTH_F64,
    build_sub48k_first_tap_diff, kaiser_i0_f64, kaiser_window_f64, resample_catmull_rom_dc_norm,
    sinc_f64, synthesize_kaiser_polyphase_dc_norm,
};

pub use oversample::{
    CoreOversampler, CoreOversamplerLiveHot, CoreOversamplerLiveHotV5, CoreOversamplerLiveMono1Ch,
    CoreOversamplerMasterCold, CoreOversamplerMasterV5Cold, MASTER_CTRL_DELAY_MICROCHUNKS,
    MASTER_V5_CTRL_DELAY_2X_CHUNKS, MASTER_V5_CTRL_DELAY_4X_CHUNKS, MASTER_V5_FIR_2CH_BYTES,
    MasterCtrlDelayRingCold, MasterCtrlDelayRingV5Cold, MasterCtrlSnapshotCold,
    MasterCtrlSnapshotV5Cold, MasterFir1ChBank, MasterFir2ChBank, RenderMode,
    resolve_v5_m_core_and_pdc, strip_core_mode_for,
};
pub use pooled_bus::{
    POOLED_BUS_P_HOT_BYTES, POOLED_BUS_Q_HOT_BYTES, PooledBusPHot, PooledBusQHot,
    PooledPStepParams, compute_phasor_inc_1x_and_core, step_pooled_p_subsample,
    step_pooled_p_subsample_mono4,
};
pub use slab::{
    AtomicStripParamsHot, AtomicStripStateHot, FLAG_CROSSBAR_ACTIVE, FLAG_MONO_OUT, FLAG_OS2X,
    FLAG_REFL_EXT_RING, FLAG_SINGLE_INPUT, FLAG_WET_POLARITY_INV, FLAG_XFADE_ACTIVE,
    MAX_STRIP_MODAL_BIQUADS, MAX_T_REFL_BANKS, SONA_FULL_HOT_DELTA_BYTES, SONA_LITE_HOT_BYTES,
    SONA_PRO_HOT_DELTA_BYTES, SONA_ULTRA_HOT_DELTA_BYTES, SONA_V5_STRIP_HOT_PARAMS_BYTES,
    SONA_V5_STRIP_TOTAL_HOT_BYTES, SonaColdTail, SonaFullHotDelta, SonaHotSlab, SonaLiteHotPrefix,
    SonaProHotDelta, SonaSlabBacking, SonaUltraHotDelta, StripColdMeta, TIER_SWITCH_XFADE_SAMPLES,
    TIER_UPSHIFT_RAMP_FRAMES, U1X_PDC_RING_CAP, U1X_PDC_RING_MASK, VmReloadHeadroom,
    apply_strip_ctrl_latch, check_reload_slab_capacity, compute_pooled_q_hoisted,
    compute_strip_modal_poles_q8, hoist_core_quads_and_readouts, hydrate_slab_from_dnam_bin,
    hydrate_strip_from_wire, latch_immediate_at_init_or_reset, process_block_sona,
    process_tick16_const, reload_slab_from_dnam_bin_in_place, reset_to_dc_equilibrium,
    retime_sample_rate, retime_strip_core_rate, set_offline_bounce, set_op_t_write_enable,
    set_quad_write_enable, set_render_mode, step_control_tick_3khz, step_frame_sona, switch_tier,
};
#[cfg(feature = "alloc")]
pub use slab::{SonaSlabOwnedBacking, hydrate_slab_owned, hydrate_slab_owned_with_headroom};
pub use t_reflections::{
    T_REFL_BANK_TAPS, T_REFL_EXT_RING_CAP, T_REFL_EXT_RING_MASK, T_REFL_EXT_STORAGE_F32_LEN,
    T_REFL_INLINE_RING_CAP, T_REFL_INLINE_RING_MASK, T_REFL_MAX_DELAY_48K,
    TRANSPORT_REFL_BANK16_HOT_BYTES, TRANSPORT_REFL_DAMP_STATE_BYTES, TransportReflBank16Hot,
    TransportReflDampState,
};
#[cfg(feature = "alloc")]
pub use transport::ExtRingAllocSpec;
pub use transport::{
    PartitionedSchroederBank, QuadColdMeta, QuadColdRuntime, QuadCtrlRoute, QuadEffectiveTargets,
    QuadHydrateConfig, QuadRingMut, QuadStepResult, QuadTopRead, TRANSPORT_ALLPASS_G_MAX,
    TRANSPORT_INLINE_QUAD0_CAP, TRANSPORT_MAX_EXT_CAP, TRANSPORT_MAX_QUADS, TRANSPORT_MIN_EXT_CAP,
    TRANSPORT_SCHROEDER_MAX_DELAY, TransportColdStorageSummary, TransportExtRing,
    TransportExtStorage, TransportModSlots, TransportQuadHotCompact, TransportStageState,
    TransportTopOfFrameResult, apply_transport_mod_slots, compute_quad_ext_requirements,
    compute_schroeder_requirements, compute_transport_storage_requirements,
    f32_to_fp16_rtz_with_sat, latch_quad_nonslew_targets, required_ext_elements, reset_transport,
    step_transport_end_of_frame, step_transport_end_of_frame_with_output,
    step_transport_top_of_frame, step_transport_top_of_frame_reads, tick_quad_3khz,
    tick_transport_3khz,
};
pub use zoh::{ZohRateContext, ballistic_alpha_f32, rescale_paralru_lane, round_sample_count_zoh};

use crate::math::{DefaultMathBackend, MathBackend, ScalarBackend};
use crate::types::VmError;

/// Complete real-time `SONA v5.0` DSP graph SIMD backend capability trait across all 8 ISA targets.
pub trait GraphBackend: MathBackend {
    /// Processes a stereo audio block on `slab` (`#[target_feature]`-specialized on `X86Avx2Fma`).
    #[inline(always)]
    fn process_block_slab(
        slab: &mut SonaHotSlab<'_, Self>,
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) -> Result<(), VmError> {
        process_block_sona(slab, in_l, in_r, out_l, out_r)
    }

    /// Processes a fixed `16`-frame slice on `slab`.
    #[inline(always)]
    fn process_tick16_slab(
        slab: &mut SonaHotSlab<'_, Self>,
        in_l: &[f32; 16],
        in_r: &[f32; 16],
        out_l: &mut [f32; 16],
        out_r: &mut [f32; 16],
    ) -> Result<(), VmError> {
        slab.process_tick16_const(in_l, in_r, out_l, out_r)
    }

    /// Steps one stereo host sample (`RenderMode::Live` or `RenderMode::Master`) on `slab`.
    #[inline(always)]
    fn step_frame_slab(
        slab: &mut SonaHotSlab<'_, Self>,
        in_l: f32,
        in_r: f32,
    ) -> Result<(f32, f32), VmError> {
        step_frame_sona(slab, in_l, in_r)
    }

    /// Executes one `3 kHz` control boundary tick on `slab`.
    #[inline(always)]
    fn step_control_tick_slab(slab: &mut SonaHotSlab<'_, Self>) {
        step_control_tick_3khz(slab);
    }
}

impl GraphBackend for ScalarBackend {}
#[cfg(target_arch = "aarch64")]
impl GraphBackend for crate::math::aarch64::NeonBackend {}
#[cfg(target_arch = "aarch64")]
impl GraphBackend for crate::math::aarch64::ArmSve2Backend {}
#[cfg(target_arch = "aarch64")]
impl GraphBackend for crate::math::aarch64::ArmSmeBackend {}
#[cfg(target_arch = "x86_64")]
impl GraphBackend for crate::math::x86::X86Sse2Backend {}
#[cfg(target_arch = "x86_64")]
impl GraphBackend for crate::math::x86::X86Sse42Backend {}
#[cfg(target_arch = "x86_64")]
impl GraphBackend for crate::math::x86::X86Avx2FmaBackend {
    #[inline(always)]
    fn process_block_slab(
        slab: &mut SonaHotSlab<'_, Self>,
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) -> Result<(), VmError> {
        crate::math::x86::avx2::dispatch_avx2_process_block(slab, in_l, in_r, out_l, out_r)
    }

    #[inline(always)]
    fn process_tick16_slab(
        slab: &mut SonaHotSlab<'_, Self>,
        in_l: &[f32; 16],
        in_r: &[f32; 16],
        out_l: &mut [f32; 16],
        out_r: &mut [f32; 16],
    ) -> Result<(), VmError> {
        crate::math::x86::avx2::dispatch_avx2_process_tick16(slab, in_l, in_r, out_l, out_r)
    }

    #[inline(always)]
    fn step_frame_slab(
        slab: &mut SonaHotSlab<'_, Self>,
        in_l: f32,
        in_r: f32,
    ) -> Result<(f32, f32), VmError> {
        crate::math::x86::avx2::dispatch_avx2_step_frame(slab, in_l, in_r)
    }

    #[inline(always)]
    fn step_control_tick_slab(slab: &mut SonaHotSlab<'_, Self>) {
        crate::math::x86::avx2::dispatch_avx2_step_control_tick(slab);
    }
}
#[cfg(target_arch = "wasm32")]
impl GraphBackend for crate::math::wasm::WasmSimd128Backend {}

/// Concrete `DefaultMathBackend` audit entry point stepping a single `SONA v5.0` stereo strip.
#[inline(never)]
pub fn sona_graph_step_strip_v5_default(
    u_lr: [f32; 2],
    state: &mut AtomicStripStateHot,
    params: &AtomicStripParamsHot,
    meta: &StripColdMeta,
) -> [f32; 2] {
    type S8 = <DefaultMathBackend as MathBackend>::Stereo8;
    let mut st = state.load_stereo8::<DefaultMathBackend>();
    let kp = params.decode_to_kernel_params::<DefaultMathBackend>(meta);
    let hwy_in = dnam_kernels::StripHighwayInStereo {
        u_in: u_lr,
        s_core_lt: [0.0; 2],
        v_t: [0.0; 2],
    };
    let zero_s8 = <S8 as dnam_kernels::StereoVec8>::zero();
    let step = dnam_kernels::step_strip_v5_stereo8(
        hwy_in,
        zero_s8,
        dnam_kernels::StripCoreMode::Live2x,
        &mut st,
        None,
        &kp,
    );
    state.store_stereo8::<DefaultMathBackend>(&st);
    step.s_core_out
}

/// Concrete `DefaultMathBackend` audit entry point stepping a `TransportReflBank16Hot` bank.
#[inline(never)]
pub fn sona_graph_t_refl_step_default(
    bank: &TransportReflBank16Hot,
    damp: &mut TransportReflDampState,
    ring_l: &[f32; T_REFL_INLINE_RING_CAP],
    ring_r: &[f32; T_REFL_INLINE_RING_CAP],
    write_idx: usize,
) -> [f32; 2] {
    bank.step_stereo_backend::<DefaultMathBackend>(
        damp,
        ring_l,
        ring_r,
        write_idx,
        T_REFL_INLINE_RING_MASK,
    )
}

/// Concrete `DefaultMathBackend` audit entry point stepping front-end `D0FrontHot`.
#[inline(never)]
pub fn sona_graph_d0_front_step_default(
    d0: &mut D0FrontHot,
    x_l: f32,
    x_r: f32,
    cic_accum: &mut [f32; 4],
) -> (f32, f32) {
    d0.step_frame(x_l, x_r, 1.0, cic_accum)
}

/// Concrete `DefaultMathBackend` audit entry point stepping `PooledBusPHot`.
#[inline(never)]
pub fn sona_graph_pooled_p_step_default(
    bus_p: &mut PooledBusPHot,
    phasors: &mut dnam_kernels::PhasorQ32Bank4,
    u_core_lr: [f32; 2],
    params: &PooledPStepParams<<DefaultMathBackend as MathBackend>::Vec4>,
) -> [f32; 2] {
    step_pooled_p_subsample::<DefaultMathBackend>(bus_p, phasors, u_core_lr, params).1
}

/// Concrete `DefaultMathBackend` audit entry point executing Top-of-Frame transport reads.
#[inline(never)]
pub fn sona_graph_transport_top_default(
    state: &mut TransportStageState<'_, '_>,
    schroeders: &mut [PartitionedSchroederBank<'_>],
    effective: &[QuadEffectiveTargets],
    x_tank_lr: (f32, f32),
    stage_dry_mix_eff: f32,
) -> Result<TransportTopOfFrameResult, crate::types::VmError> {
    step_transport_top_of_frame::<DefaultMathBackend>(
        state,
        schroeders,
        effective,
        x_tank_lr,
        stage_dry_mix_eff,
    )
}

/// Concrete `DefaultMathBackend` audit entry point executing End-of-Frame transport writes.
#[inline(never)]
pub fn sona_graph_transport_end_default(
    state: &mut TransportStageState<'_, '_>,
    effective: &[QuadEffectiveTargets],
    reads: &[QuadTopRead; TRANSPORT_MAX_QUADS],
    x_tank_lr: (f32, f32),
    stage_dry_mix_eff: f32,
) -> Result<((f32, f32), bool), crate::types::VmError> {
    step_transport_end_of_frame_with_output::<DefaultMathBackend>(
        state,
        effective,
        reads,
        x_tank_lr,
        stage_dry_mix_eff,
    )
}

/// Concrete `DefaultMathBackend` audit entry point stepping `Op-N[Pre] v4` (`Pooled Q`).
#[inline(never)]
pub fn sona_graph_op_n_pre_step_default(
    state: &mut dnam_kernels::OpNPreV4HotState,
    in_l: f32,
    in_r: f32,
    hoisted: &dnam_kernels::OpNPreV4Hoisted,
) -> (f32, f32) {
    state.step_stereo(in_l, in_r, hoisted)
}

/// Concrete `DefaultMathBackend` audit entry point dispatching the `3 kHz` `Op-T` transport tick.
#[inline(never)]
pub fn sona_graph_dispatch_transport_3khz_default(
    quads: &mut [TransportQuadHotCompact],
    metas: &[QuadColdMeta],
    p_q: usize,
    slots: &TransportModSlots,
    routes: &[QuadCtrlRoute],
    rings: (
        &mut [TransportExtRing<'_>],
        &mut [PartitionedSchroederBank<'_>],
    ),
    targets: (&mut [QuadEffectiveTargets], &mut [QuadColdRuntime]),
) {
    tick_transport_3khz(quads, metas, p_q, slots, routes, rings, targets);
}

/// Concrete `DefaultMathBackend` audit entry point stepping `T1+` octave-band tracker.
#[inline(never)]
pub fn sona_graph_t1_plus_step_default(
    kernel: &mut dnam_kernels::T1PlusKernel,
    i_l: f32,
    q_l: f32,
    i_r: f32,
    q_r: f32,
    params: &dnam_kernels::T1PlusParams,
) -> [f32; 8] {
    kernel.step_stereo(i_l, q_l, i_r, q_r, params)
}

#[cfg(test)]
mod tests {
    use super::*;
    use dnam_kernels::KernelVec4;

    #[test]
    fn test_sona_graph_v5_default_audit_entrypoints() {
        let mut st = AtomicStripStateHot::zero();
        let params = AtomicStripParamsHot::identity_silent();
        let meta = StripColdMeta::identity_silent();
        let out = sona_graph_step_strip_v5_default([0.25, -0.25], &mut st, &params, &meta);
        assert!(out[0].is_finite() && out[1].is_finite());

        let refl = TransportReflBank16Hot::zero();
        let mut damp = TransportReflDampState::zero();
        let ring = [0.0_f32; T_REFL_INLINE_RING_CAP];
        let yr = sona_graph_t_refl_step_default(&refl, &mut damp, &ring, &ring, 0);
        assert!(yr[0].is_finite() && yr[1].is_finite());

        let mut d0 = D0FrontHot::idle();
        let mut cic = [0.0_f32; 4];
        let yd0 = sona_graph_d0_front_step_default(&mut d0, 0.2, -0.1, &mut cic);
        assert!(yd0.0.is_finite() && yd0.1.is_finite());

        let mut bp = PooledBusPHot::new_48k();
        let mut ph = dnam_kernels::PhasorQ32Bank4::new([0; 4], [0; 4]);
        let v0 = <<DefaultMathBackend as MathBackend>::Vec4 as KernelVec4>::zero();
        let p_params = PooledPStepParams {
            t1_params: dnam_kernels::T1PlusParams::default(),
            basis_w: dnam_kernels::CarrierBasisWeightsVec4 {
                w0: v0,
                w1: v0,
                w2: v0,
            },
            st_cos: <<DefaultMathBackend as MathBackend>::Vec4 as KernelVec4>::splat(1.0),
            st_sin: v0,
            op_p_gain: 0.0,
        };
        let sub = sona_graph_pooled_p_step_default(&mut bp, &mut ph, [0.1, -0.1], &p_params);
        assert!(sub[0].is_finite() && sub[1].is_finite());

        let mut quads = [TransportQuadHotCompact::default()];
        let metas = [QuadColdMeta::default()];
        let mut inline_q0_ring = [[0_u16; 4]; TRANSPORT_INLINE_QUAD0_CAP];
        let mut effective = [QuadEffectiveTargets::default()];
        let mut runtimes = [QuadColdRuntime::default()];
        let slots = TransportModSlots::default();
        sona_graph_dispatch_transport_3khz_default(
            &mut quads,
            &metas,
            1,
            &slots,
            &[],
            (&mut [], &mut []),
            (&mut effective, &mut runtimes),
        );
        let mut state = TransportStageState {
            quads: &mut quads,
            metas: &metas,
            runtimes: &mut runtimes,
            p_q: 1,
            inline_q0_ring: &mut inline_q0_ring,
            ext_rings: &mut [],
        };
        let top =
            sona_graph_transport_top_default(&mut state, &mut [], &effective, (0.1, -0.1), 1.0)
                .unwrap();
        let (end_lr, _sat) =
            sona_graph_transport_end_default(&mut state, &effective, &top.reads, (0.1, -0.1), 1.0)
                .unwrap();
        assert!(end_lr.0.is_finite() && end_lr.1.is_finite());

        let mut op_n_pre = dnam_kernels::OpNPreV4HotState::zero();
        let hoisted = dnam_kernels::OpNPreV4Hoisted::bypass();
        let n_out = sona_graph_op_n_pre_step_default(&mut op_n_pre, 0.3, -0.2, &hoisted);
        assert!(n_out.0.is_finite() && n_out.1.is_finite());

        let mut t1_plus = dnam_kernels::T1PlusKernel::new();
        let t1_params = dnam_kernels::T1PlusParams::default();
        let f_bands =
            sona_graph_t1_plus_step_default(&mut t1_plus, 0.1, -0.1, 0.2, -0.2, &t1_params);
        assert!(f_bands.iter().all(|v| v.is_finite()));
    }
}
