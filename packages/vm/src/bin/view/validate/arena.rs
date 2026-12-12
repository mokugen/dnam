//! Fail-closed `SONA v5.0` arena header, continuous-time strip/modal/ER/FIR/transport, and
//! `ControlBusV5Wire` validation (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `ADR-0030`).

#![forbid(unsafe_code)]

use crate::bin::arena_wire::{
    Arena0LiteWire, Arena1FullDeltaWire, Arena2ProDeltaWire, Arena3UltraDeltaWire,
    LModalSvfQuadWire, NODE1_MIN_TAU_FB_48K, PIPE_CANONICAL_V5_SONA, SONA_META_RESERVED_MASK,
    SONA_V5_CELL_VERSION_MAJOR, SONA_V5_CELL_VERSION_MINOR, STRIP_RECT_SIGN_MASK_VALID,
    SonaV5AtomicStripWire, SonaV5MetaAndPooledPQWire, SparseErBank8Wire, TRANSPORT_FLAG_EXT_F32,
    TransportQuadWire,
};
use crate::bin::header::{DnamBinRuntimeMetaWire, SONA_CELL_MAGIC};
use crate::math::fp16_to_f32;
use crate::types::VmError;

pub(in crate::bin::view) struct ArenaValidationInput<'a> {
    pub arena0: &'a Arena0LiteWire,
    pub arena1: Option<&'a Arena1FullDeltaWire>,
    pub arena2: Option<&'a Arena2ProDeltaWire>,
    pub arena3: Option<&'a Arena3UltraDeltaWire>,
    pub max_present_tier: usize,
    pub meta: &'a DnamBinRuntimeMetaWire,
}

#[inline]
fn all_f32_finite(vals: &[zerocopy::byteorder::little_endian::F32]) -> bool {
    vals.iter().all(|v| v.get().is_finite())
}

#[inline]
fn all_fp16_finite(vals: &[zerocopy::byteorder::little_endian::U16]) -> bool {
    vals.iter().all(|v| fp16_to_f32(v.get()).is_finite())
}

fn validate_meta_and_pooled_pq(
    meta_pq: &SonaV5MetaAndPooledPQWire,
    max_present_tier: usize,
) -> Result<(), VmError> {
    let cd = &meta_pq.cell_desc;
    let expected_tier_mask = (1_u16 << (max_present_tier + 1)) - 1;
    if cd.magic != SONA_CELL_MAGIC
        || cd.version_major.get() != SONA_V5_CELL_VERSION_MAJOR
        || cd.version_minor.get() != SONA_V5_CELL_VERSION_MINOR
        || (cd.tier_flags.get() & 0x000F) != expected_tier_mask
        || (cd.tier_flags.get() & !0x000F) != 0
        || !(cd.oversample_factor.get() == 1 || cd.oversample_factor.get() == 2)
        || meta_pq.pipeline_flags.get() != PIPE_CANONICAL_V5_SONA
        || (meta_pq.sona_meta_flags.get() & SONA_META_RESERVED_MASK) != 0
        || cd.cell_flags.get() != meta_pq.sona_meta_flags.get()
        || meta_pq.reserved_hdr.iter().any(|&b| b != 0)
        || meta_pq.reserved_p.iter().any(|&b| b != 0)
        || meta_pq.reserved_tail.iter().any(|&b| b != 0)
        || meta_pq.quantizer.reserved.iter().any(|&b| b != 0)
        || meta_pq.temporal_route.reserved.iter().any(|&b| b != 0)
    {
        return Err(VmError::InvalidArenaHeader);
    }
    if !all_f32_finite(&meta_pq.tier_gain_trim)
        || !all_f32_finite(&meta_pq.g_di_lr)
        || !meta_pq.op_p_fc_trk_log2_hz.get().is_finite()
        || !all_f32_finite(&meta_pq.phasor_freq_hz)
        || !meta_pq.anti_zipper_ramp_scale.get().is_finite()
        || !meta_pq.quantizer.gamma_bc.get().is_finite()
        || !meta_pq.quantizer.zoh_rate_hz.get().is_finite()
        || meta_pq.quantizer.zoh_rate_hz.get() < 0.0
    {
        return Err(VmError::InvalidArenaHeader);
    }
    let tau_fb = meta_pq.temporal_route.node1_tau_fb_48k.get();
    if !tau_fb.is_finite() || (tau_fb != 0.0 && tau_fb < NODE1_MIN_TAU_FB_48K) {
        return Err(VmError::InvalidArenaHeader);
    }
    Ok(())
}

fn validate_strip(strip: &SonaV5AtomicStripWire) -> Result<(), VmError> {
    if strip._pad_64.iter().any(|&b| b != 0) {
        return Err(VmError::InvalidArenaHeader);
    }
    if !all_fp16_finite(&strip.w_in_mid_fp16) || !all_fp16_finite(&strip.w_in_side_fp16) {
        return Err(VmError::InvalidArenaHeader);
    }
    for st in &strip.stages_l {
        if !all_f32_finite(&st.log2_fc_hz)
            || !all_fp16_finite(&st.k_fp16)
            || !all_fp16_finite(&st.c_lp_fp16)
            || !all_fp16_finite(&st.c_bp_fp16)
            || !all_fp16_finite(&st.c_u_fp16)
            || !all_fp16_finite(&st.env_w_g_fp16)
            || !all_fp16_finite(&st.env_w_k_fp16)
            || !all_fp16_finite(&st.p_w_g_fp16)
        {
            return Err(VmError::InvalidArenaHeader);
        }
    }
    for st in &strip.stages_m {
        if st.reserved.get() != 0
            || !fp16_to_f32(st.ms_couple_fp16.get()).is_finite()
            || !st.cols_fp16.iter().all(|c| all_fp16_finite(c))
        {
            return Err(VmError::InvalidArenaHeader);
        }
    }
    for st in &strip.stages_d {
        if !all_f32_finite(&st.tau_atk_inv_hz)
            || !all_f32_finite(&st.tau_rel_inv_hz)
            || st.tau_atk_inv_hz.iter().any(|v| v.get() < 0.0)
            || st.tau_rel_inv_hz.iter().any(|v| v.get() < 0.0)
            || !all_fp16_finite(&st.beta_signed_fp16)
            || !all_fp16_finite(&st.beta_rect_fp16)
            || !all_fp16_finite(&st.stereo_link_fp16)
            || !all_fp16_finite(&st.vca_theta_lin_fp16)
            || !all_fp16_finite(&st.vca_c_knee_fp16)
            || !all_fp16_finite(&st.vca_l_scale_fp16)
            || !all_fp16_finite(&st.vca_slope_fp16)
            || !all_fp16_finite(&st.vca_b_makeup_fp16)
            || !all_fp16_finite(&st.w_p_fp16)
            || !all_fp16_finite(&st.b_dyn_fp16)
        {
            return Err(VmError::InvalidArenaHeader);
        }
    }
    for st in &strip.stages_s {
        if st.reserved.get() != 0
            || (st.rect_sign_mask.get() & !STRIP_RECT_SIGN_MASK_VALID) != 0
            || !all_fp16_finite(&st.drive_fp16)
            || !all_fp16_finite(&st.g_even_fp16)
            || !all_fp16_finite(&st.wf_mix_fp16)
            || !all_fp16_finite(&st.lin_mix_fp16)
        {
            return Err(VmError::InvalidArenaHeader);
        }
    }
    if !all_f32_finite(&strip.w_ro_lr_f32[0]) || !all_f32_finite(&strip.w_ro_lr_f32[1]) {
        return Err(VmError::InvalidArenaHeader);
    }
    for mode in &strip.w_ro_head_fp16 {
        if !all_fp16_finite(&mode[0]) || !all_fp16_finite(&mode[1]) {
            return Err(VmError::InvalidArenaHeader);
        }
    }
    Ok(())
}

fn validate_l_modal_quads(quads: &[LModalSvfQuadWire; 2]) -> Result<(), VmError> {
    for q in quads {
        if q._pad_64.iter().any(|&b| b != 0)
            || !all_f32_finite(&q.log2_fc_hz)
            || !all_fp16_finite(&q.k_fp16)
            || !all_fp16_finite(&q.c_cross_fp16)
            || !all_f32_finite(&q.b_gamma)
            || !all_f32_finite(&q.w_lp_l)
            || !all_f32_finite(&q.w_lp_r)
            || !all_f32_finite(&q.w_bp_l)
            || !all_f32_finite(&q.w_bp_r)
        {
            return Err(VmError::InvalidArenaHeader);
        }
    }
    Ok(())
}

fn validate_sparse_er(er: &SparseErBank8Wire) -> Result<(), VmError> {
    if !all_f32_finite(&er.delay_samples_48k)
        || er.delay_samples_48k.iter().any(|v| v.get() < 0.0)
        || !all_f32_finite(&er.gain_l_f32)
        || !all_f32_finite(&er.gain_r_f32)
        || !all_f32_finite(&er.damp_log2_fc_hz)
    {
        return Err(VmError::InvalidArenaHeader);
    }
    Ok(())
}

fn validate_transport_quad(q: &TransportQuadWire) -> Result<(), VmError> {
    if (q.flags & !TRANSPORT_FLAG_EXT_F32) != 0 || q.reserved != 0 {
        return Err(VmError::InvalidArenaHeader);
    }
    if q.reserved_52_56.get().to_bits() != 0 || q.reserved_v4_ext.iter().any(|v| v.get() != 0) {
        return Err(VmError::InvalidArenaHeader);
    }
    let packed_src = q.lfo_lane_src_packed.get();
    for lane in 0..4 {
        if ((packed_src >> (lane * 4)) & 0x0F) > 4 {
            return Err(VmError::InvalidArenaHeader);
        }
    }
    if !all_f32_finite(&q.delay_samples)
        || !all_f32_finite(&q.ramp_spans_samples)
        || !q.g_loop.get().is_finite()
        || !q.r_dc.get().is_finite()
        || !q.damp_pole.get().is_finite()
        || !q.lfo_rate_hz.get().is_finite()
        || !q.ramp_rate_hz.get().is_finite()
    {
        return Err(VmError::InvalidArenaHeader);
    }
    Ok(())
}

pub(in crate::bin::view) fn validate_arenas_v5(
    inp: ArenaValidationInput<'_>,
) -> Result<(), VmError> {
    validate_meta_and_pooled_pq(&inp.arena0.meta_and_pooled_pq, inp.max_present_tier)?;
    validate_strip(&inp.arena0.strip_0)?;
    if !all_f32_finite(&inp.arena0.t_dense_lite.fir_l)
        || !all_f32_finite(&inp.arena0.t_dense_lite.fir_r)
    {
        return Err(VmError::InvalidArenaHeader);
    }
    validate_l_modal_quads(&inp.arena0.l_modal_lite)?;
    validate_sparse_er(&inp.arena0.t_sparse_er_lite)?;
    validate_transport_quad(&inp.arena0.transport_lite)?;
    inp.arena0.control_bus.validate()?;

    let mut any_ext = (inp.arena0.transport_lite.flags & TRANSPORT_FLAG_EXT_F32) != 0;
    if let Some(a1) = inp.arena1 {
        validate_strip(&a1.strip_1)?;
        if !all_f32_finite(&a1.t_dense_full.fir_l) || !all_f32_finite(&a1.t_dense_full.fir_r) {
            return Err(VmError::InvalidArenaHeader);
        }
        validate_l_modal_quads(&a1.l_modal_full)?;
        validate_sparse_er(&a1.t_sparse_er_full)?;
        validate_transport_quad(&a1.transport_full)?;
        any_ext |= (a1.transport_full.flags & TRANSPORT_FLAG_EXT_F32) != 0;
    }
    if let Some(a2) = inp.arena2 {
        for s in &a2.strips_pro {
            validate_strip(s)?;
        }
        if !all_f32_finite(&a2.t_dense_pro.fir_l) || !all_f32_finite(&a2.t_dense_pro.fir_r) {
            return Err(VmError::InvalidArenaHeader);
        }
        validate_l_modal_quads(&a2.l_modal_pro)?;
        validate_sparse_er(&a2.t_sparse_er_pro)?;
        validate_transport_quad(&a2.transport_pro)?;
        any_ext |= (a2.transport_pro.flags & TRANSPORT_FLAG_EXT_F32) != 0;
    }
    if let Some(a3) = inp.arena3 {
        for s in &a3.strips_ultra {
            validate_strip(s)?;
        }
        if !all_f32_finite(&a3.t_dense_ultra.fir_l) || !all_f32_finite(&a3.t_dense_ultra.fir_r) {
            return Err(VmError::InvalidArenaHeader);
        }
        validate_l_modal_quads(&a3.l_modal_ultra)?;
        validate_sparse_er(&a3.t_sparse_er_ultra)?;
        validate_transport_quad(&a3.transport_ultra)?;
        any_ext |= (a3.transport_ultra.flags & TRANSPORT_FLAG_EXT_F32) != 0;
    }

    if any_ext && inp.meta.ext_ring_format != 1 {
        return Err(VmError::InvalidHeaderFlagsOrReserved);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::{F32, U16};

    #[test]
    fn test_v5_arena_fail_closed_checks() {
        let a0 = Arena0LiteWire::default_v5();
        let meta = DnamBinRuntimeMetaWire::new_zeroed();
        assert!(
            validate_arenas_v5(ArenaValidationInput {
                arena0: &a0,
                arena1: None,
                arena2: None,
                arena3: None,
                max_present_tier: 0,
                meta: &meta,
            })
            .is_ok()
        );

        let mut bad_tau = a0;
        bad_tau.meta_and_pooled_pq.temporal_route.node1_tau_fb_48k = F32::new(32.0);
        assert_eq!(
            validate_arenas_v5(ArenaValidationInput {
                arena0: &bad_tau,
                arena1: None,
                arena2: None,
                arena3: None,
                max_present_tier: 0,
                meta: &meta,
            }),
            Err(VmError::InvalidArenaHeader)
        );

        let mut bad_rect = a0;
        bad_rect.strip_0.stages_s[0].rect_sign_mask = U16::new(0x0010);
        assert_eq!(
            validate_arenas_v5(ArenaValidationInput {
                arena0: &bad_rect,
                arena1: None,
                arena2: None,
                arena3: None,
                max_present_tier: 0,
                meta: &meta,
            }),
            Err(VmError::InvalidArenaHeader)
        );

        let mut bad_tr = a0;
        bad_tr.transport_lite.flags = 0x01;
        assert_eq!(
            validate_arenas_v5(ArenaValidationInput {
                arena0: &bad_tr,
                arena1: None,
                arena2: None,
                arena3: None,
                max_present_tier: 0,
                meta: &meta,
            }),
            Err(VmError::InvalidArenaHeader)
        );
    }
}
