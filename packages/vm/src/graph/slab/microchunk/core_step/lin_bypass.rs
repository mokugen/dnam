//! Chunk-level `lin_mix == 1.0` (`0x3C00` all-4-lanes) & unused-`ParaLRU` linear-only fast
//! bypass (`#![no_std]`, `#![forbid(unsafe_code)]`, `0-ULP` parity with full `CoreQuad v4` path).

#![forbid(unsafe_code)]

use dnam_kernels::{
    CoreQuadV4Block0StateStereo8, CoreQuadV4LinearBypassHoistedStereo8, SonaToneFoldedBlock0,
    StereoVec8, f32_to_fp16, step_core_quad_v4_lin_bypass_hoisted_stereo8,
    step_core_quad_v4_phs_lin_bypass_hoisted_stereo8, step_front_svf_pre_bank_hoisted_stereo8,
};

use crate::graph::GraphBackend;
use crate::graph::oversample::RenderMode;
use crate::math::SimdVec4;

use super::super::super::layout::{
    CoreQuadReadoutRegs, CrossbarFrame, SONA_INTERBLOCK_TILES, SonaHotSlab,
};
use super::super::quad_major::PreparedMicrochunkInputs;
use super::super::quad_major::front_svf::{HoistedFrontSvfSlot, decode_front_svf_hoisted};
use super::{
    CoreQuadChunkAccumulators, SONA_SRC_OUTGOING_TILES, TILE_EMPTY, tier_first_incoming_tile_mask,
};

const FP16_ONE_BITS: u16 = 0x3C00;
const _: () = assert!(f32_to_fp16(1.0) == FP16_ONE_BITS);

#[inline(always)]
fn fp16_arr4_is_zero(vals: &[u16; 4]) -> bool {
    ((vals[0] | vals[1] | vals[2] | vals[3]) & 0x7FFF) == 0
}

/// Evaluates uncached whether quad `q` satisfies all `lin_mix == 1.0` (`0x3C00`) & unused-`ParaLRU`
/// linear-only fast-bypass preconditions (`ref[dsp.op-n.core.matryoshka-blocks]`).
pub(crate) fn is_quad_lin_bypass_uncached<B: GraphBackend>(
    slab: &SonaHotSlab<'_, B>,
    q: usize,
    num_tiles: usize,
) -> bool {
    let qh = slab.core_quad_hot(q);
    if qh.lin_mix_fp16 != [FP16_ONE_BITS; 4]
        || !fp16_arr4_is_zero(&qh.d_pre_fp16)
        || !fp16_arr4_is_zero(&qh.se_d_bus_fp16)
    {
        return false;
    }
    let ro = slab.readout_hot(q);
    if !fp16_arr4_is_zero(&ro.pre_conv_lru_l_fp16)
        || !fp16_arr4_is_zero(&ro.pre_conv_lru_r_fp16)
        || !fp16_arr4_is_zero(&ro.direct_lru_l_fp16)
        || !fp16_arr4_is_zero(&ro.direct_lru_r_fp16)
    {
        return false;
    }
    for &tile_raw in &SONA_SRC_OUTGOING_TILES[q] {
        if tile_raw == TILE_EMPTY {
            break;
        }
        let t_idx = usize::from(tile_raw);
        if t_idx >= num_tiles {
            continue;
        }
        let w_lru = &slab.tile_hot(t_idx).w_lru_4x4_fp16;
        if !(fp16_arr4_is_zero(&w_lru[0])
            && fp16_arr4_is_zero(&w_lru[1])
            && fp16_arr4_is_zero(&w_lru[2])
            && fp16_arr4_is_zero(&w_lru[3]))
        {
            return false;
        }
    }
    true
}

/// Computes the bitmask of active `CoreQuad`s (`0..num_quads`) eligible for linear-only bypass.
pub(crate) fn compute_quad_lin_bypass_mask<B: GraphBackend>(slab: &SonaHotSlab<'_, B>) -> u16 {
    let (num_quads, num_tiles) = super::active_quad_and_tile_counts(slab.lite.tier);
    let mut mask = 0_u16;
    for q in 0..num_quads {
        if is_quad_lin_bypass_uncached(slab, q, num_tiles) {
            mask |= 1_u16 << q;
        }
    }
    mask
}

/// Recomputes and caches `slab.lite.quad_lin_bypass_mask` after hydration, reload, or tier switch.
pub(crate) fn refresh_quad_lin_bypass_mask<B: GraphBackend>(slab: &mut SonaHotSlab<'_, B>) {
    slab.lite.quad_lin_bypass_mask = compute_quad_lin_bypass_mask(slab);
}

/// Returns `true` in `O(1)` via the hydrated `quad_lin_bypass_mask` bitmask when quad `q` can run
/// the `0-ULP` linear-only bypass (`ref[dsp.op-n.core.matryoshka-blocks]`).
#[inline(always)]
pub(in super::super) fn can_fast_bypass_lin_mix<B: GraphBackend>(
    slab: &SonaHotSlab<'_, B>,
    q: usize,
    _num_tiles: usize,
) -> bool {
    ((slab.lite.quad_lin_bypass_mask >> q) & 1) != 0
}

/// Decodes only the linear SVF, folded tone, `g0`, and `out_gain` registers for bypassed `lin_mix == 1.0` quads.
#[inline(always)]
pub(crate) fn decode_core_quad_linear_bypass<B: GraphBackend, const BLOCK0_PHS: bool>(
    slab: &SonaHotSlab<'_, B>,
    q: usize,
) -> CoreQuadV4LinearBypassHoistedStereo8<B::Stereo8> {
    let cold = slab.cold();
    let qh = slab.core_quad_hot(q);
    let ext = slab.core_quad_ext(q);
    let l0 = q * 4;
    let use_delayed = matches!(cold.render_mode, RenderMode::Master) && cold.zoh.m_core == 4;
    let (lane_g, lane_k) = if use_delayed {
        let act = &cold.master_os.active_master_core_ctrl;
        (&act.lane_g_scale, &act.lane_k_delta)
    } else {
        (&cold.lane_g_scale, &cold.lane_k_delta)
    };
    let g_scale = B::Vec4::load(&[lane_g[l0], lane_g[l0 + 1], lane_g[l0 + 2], lane_g[l0 + 3]]);
    let k_delta = B::Vec4::load(&[lane_k[l0], lane_k[l0 + 1], lane_k[l0 + 2], lane_k[l0 + 3]]);
    let g = B::Vec4::load(&qh.svf_g)
        .mul(g_scale)
        .clamp(B::Vec4::splat(1.0e-5), B::Vec4::splat(64.0));
    let k = B::fp16x4_to_vec4(&qh.svf_k_fp16)
        .add(k_delta)
        .clamp(B::Vec4::zero(), B::Vec4::splat(8.0));
    let tone = SonaToneFoldedBlock0 {
        c_lp: B::fp16x4_to_vec4(&qh.c_lp_fp16),
        c_bp: B::fp16x4_to_vec4(&qh.c_bp_fp16),
        c_kbp: B::fp16x4_to_vec4(&qh.c_kbp_fp16),
        c_u: B::fp16x4_to_vec4(&qh.c_u_fp16),
    };
    let svf_k_nl = B::fp16x4_to_vec4(&qh.svf_k_nl_fp16);
    let g0 = B::fp16x4_to_vec4(&qh.g0_fp16);
    let out_gain = B::fp16x4_to_vec4(&ext.out_gain_fp16);
    CoreQuadV4LinearBypassHoistedStereo8::from_linear_params::<BLOCK0_PHS>(
        g, k, &tone, svf_k_nl, g0, out_gain,
    )
}

#[inline(always)]
pub(super) fn eval_core_quad_step_lin_bypass<
    B: GraphBackend,
    const BLOCK0_PHS: bool,
    const MASTER_BOX2: bool,
>(
    q: usize,
    slab: &mut SonaHotSlab<'_, B>,
    u_q: B::Stereo8,
) -> B::Stereo8 {
    let hoisted_lin = decode_core_quad_linear_bypass::<B, BLOCK0_PHS>(slab, q);
    let eff_odd = if BLOCK0_PHS {
        let block = *slab.state_mut(q);
        let phs = if let Some(slot) = slab.block0_phs_state_mut(q) {
            *slot
        } else {
            [B::Stereo8::zero(); 2]
        };
        let mut state = CoreQuadV4Block0StateStereo8 {
            block,
            svf_lin_s1: phs[0],
            svf_lin_s2: phs[1],
        };
        let o = step_core_quad_v4_phs_lin_bypass_hoisted_stereo8(u_q, &mut state, &hoisted_lin);
        state.block.lru_v = B::Stereo8::zero();
        state.block.adaa_prev = B::Stereo8::zero();
        *slab.state_mut(q) = state.block;
        if let Some(slot) = slab.block0_phs_state_mut(q) {
            *slot = [state.svf_lin_s1, state.svf_lin_s2];
        }
        o
    } else {
        let mut state_q = *slab.state_mut(q);
        let o = step_core_quad_v4_lin_bypass_hoisted_stereo8(u_q, &mut state_q, &hoisted_lin);
        state_q.lru_v = B::Stereo8::zero();
        state_q.adaa_prev = B::Stereo8::zero();
        *slab.state_mut(q) = state_q;
        o
    };
    if MASTER_BOX2 {
        slab.cold_mut().master_os.box2_prev_quad[q] = [[0.0; 4]; 4];
    }
    eff_odd
}

#[inline(always)]
fn couple_lin_bypass_sub_input<B: GraphBackend, const BLOCK0_PHS: bool>(
    prev_quad_in: B::Stereo8,
    u_sub_s: (f32, f32),
    crossbar_active: bool,
    cb: &CrossbarFrame<B::Vec4>,
    reg_q: &CoreQuadReadoutRegs<B::Vec4, B::Stereo8>,
) -> B::Stereo8 {
    let mut u_q = dnam_kernels::couple_ms_input_stereo8(
        if BLOCK0_PHS {
            B::Stereo8::zero()
        } else {
            prev_quad_in
        },
        u_sub_s.0,
        u_sub_s.1,
        reg_q.in_mid_weight,
        reg_q.in_side_weight,
    );
    if crossbar_active {
        let op_p_vec_w = cb.op_p_vec.mul(reg_q.op_p_w);
        let op_p_s8 = B::Stereo8::from_lr(op_p_vec_w, op_p_vec_w);
        let car_s8 = B::Stereo8::from_lr(cb.car_l.mul(reg_q.ph_w), cb.car_r.mul(reg_q.ph_w));
        u_q = u_q.add(op_p_s8.add(car_s8));
    }
    u_q
}

#[inline]
pub(in super::super) fn eval_core_quad_chunk_pass_lin_bypass<
    B: GraphBackend,
    const BLOCK0_PHS: bool,
    const SUB: usize,
    const MASTER_BOX2: bool,
    const HAS_OUTGOING: bool,
>(
    q: usize,
    num_tiles: usize,
    slab: &mut SonaHotSlab<'_, B>,
    inputs: &PreparedMicrochunkInputs<B::Vec4>,
    acc: &mut CoreQuadChunkAccumulators<'_, B::Stereo8, SUB>,
) {
    let hoisted_lin = decode_core_quad_linear_bypass::<B, BLOCK0_PHS>(slab, q);
    let mut state_q = *slab.state_mut(q);
    let mut block0_phs_state = if BLOCK0_PHS {
        let phs = if let Some(slot) = slab.block0_phs_state_mut(q) {
            *slot
        } else {
            [B::Stereo8::zero(); 2]
        };
        CoreQuadV4Block0StateStereo8 {
            block: state_q,
            svf_lin_s1: phs[0],
            svf_lin_s2: phs[1],
        }
    } else {
        CoreQuadV4Block0StateStereo8::zero()
    };
    let mut q_out_odd = [B::Stereo8::zero(); SUB];
    if BLOCK0_PHS {
        if let Some(HoistedFrontSvfSlot {
            front_idx,
            hoisted: front_hoisted,
            state: [mut front_s1, mut front_s2],
        }) = decode_front_svf_hoisted(slab, q)
        {
            {
                let reg_q = &slab.cold().core_cache.readouts[q];
                for s in 0..SUB {
                    let mut u_q = couple_lin_bypass_sub_input::<B, true>(
                        acc.quad_in[q][s],
                        inputs.u_sub[s],
                        inputs.crossbar_active,
                        &inputs.crossbar_sub[s],
                        reg_q,
                    );
                    u_q = step_front_svf_pre_bank_hoisted_stereo8::<B::Stereo8>(
                        u_q,
                        &mut front_s1,
                        &mut front_s2,
                        &front_hoisted,
                    );
                    let eff_odd = step_core_quad_v4_phs_lin_bypass_hoisted_stereo8::<B::Stereo8>(
                        u_q,
                        &mut block0_phs_state,
                        &hoisted_lin,
                    );
                    acc.pre_conv_acc[s] = acc.pre_conv_acc[s].fma(eff_odd, reg_q.pre_conv_odd);
                    acc.direct_acc[s] = acc.direct_acc[s].fma(eff_odd, reg_q.direct_odd);
                    if HAS_OUTGOING {
                        q_out_odd[s] = eff_odd;
                    }
                }
            }
            *slab.front_svf_state_mut(front_idx) = [front_s1, front_s2];
        } else {
            let reg_q = &slab.cold().core_cache.readouts[q];
            for s in 0..SUB {
                let u_q = couple_lin_bypass_sub_input::<B, true>(
                    acc.quad_in[q][s],
                    inputs.u_sub[s],
                    inputs.crossbar_active,
                    &inputs.crossbar_sub[s],
                    reg_q,
                );
                let eff_odd = step_core_quad_v4_phs_lin_bypass_hoisted_stereo8::<B::Stereo8>(
                    u_q,
                    &mut block0_phs_state,
                    &hoisted_lin,
                );
                acc.pre_conv_acc[s] = acc.pre_conv_acc[s].fma(eff_odd, reg_q.pre_conv_odd);
                acc.direct_acc[s] = acc.direct_acc[s].fma(eff_odd, reg_q.direct_odd);
                if HAS_OUTGOING {
                    q_out_odd[s] = eff_odd;
                }
            }
        }
    } else {
        let reg_q = &slab.cold().core_cache.readouts[q];
        for s in 0..SUB {
            let u_q = couple_lin_bypass_sub_input::<B, false>(
                acc.quad_in[q][s],
                inputs.u_sub[s],
                inputs.crossbar_active,
                &inputs.crossbar_sub[s],
                reg_q,
            );
            let eff_odd = step_core_quad_v4_lin_bypass_hoisted_stereo8::<B::Stereo8>(
                u_q,
                &mut state_q,
                &hoisted_lin,
            );
            acc.pre_conv_acc[s] = acc.pre_conv_acc[s].fma(eff_odd, reg_q.pre_conv_odd);
            acc.direct_acc[s] = acc.direct_acc[s].fma(eff_odd, reg_q.direct_odd);
            if HAS_OUTGOING {
                q_out_odd[s] = eff_odd;
            }
        }
    }
    if BLOCK0_PHS {
        block0_phs_state.block.lru_v = B::Stereo8::zero();
        block0_phs_state.block.adaa_prev = B::Stereo8::zero();
        *slab.state_mut(q) = block0_phs_state.block;
        if let Some(slot) = slab.block0_phs_state_mut(q) {
            *slot = [block0_phs_state.svf_lin_s1, block0_phs_state.svf_lin_s2];
        }
    } else {
        state_q.lru_v = B::Stereo8::zero();
        state_q.adaa_prev = B::Stereo8::zero();
        *slab.state_mut(q) = state_q;
    }
    if MASTER_BOX2 {
        slab.cold_mut().master_os.box2_prev_quad[q] = [[0.0; 4]; 4];
    }
    if !HAS_OUTGOING {
        return;
    }
    let first_mask = tier_first_incoming_tile_mask(num_tiles);
    for &tile_raw in &SONA_SRC_OUTGOING_TILES[q] {
        if tile_raw == TILE_EMPTY {
            break;
        }
        let t_idx = usize::from(tile_raw);
        if t_idx >= num_tiles {
            continue;
        }
        let dq = SONA_INTERBLOCK_TILES[t_idx].1;
        let w_odd_cols = slab.cold().core_cache.tile_cols_scaled[t_idx][0];
        let is_first = ((first_mask >> t_idx) & 1) != 0;
        if is_first {
            for s in 0..SUB {
                let (od_l, od_r) = q_out_odd[s].into_lr();
                let (t_l, t_r) =
                    B::fma_cols4_stereo(B::Vec4::zero(), B::Vec4::zero(), w_odd_cols, od_l, od_r);
                acc.quad_in[dq][s] = B::Stereo8::from_lr(t_l, t_r);
            }
        } else {
            for s in 0..SUB {
                let (t_l, t_r) = acc.quad_in[dq][s].into_lr();
                let (od_l, od_r) = q_out_odd[s].into_lr();
                let (t_l, t_r) = B::fma_cols4_stereo(t_l, t_r, w_odd_cols, od_l, od_r);
                acc.quad_in[dq][s] = B::Stereo8::from_lr(t_l, t_r);
            }
        }
    }
}
