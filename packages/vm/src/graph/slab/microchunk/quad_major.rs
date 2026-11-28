//! Quad-major `4`-frame / `8`-subsample register-resident microchunk execution
//! (`#![no_std]`, `#![forbid(unsafe_code)]`, `0-ULP` parity vs 4× `step_frame_sona`).

#![forbid(unsafe_code)]

mod prepare;

use dnam_kernels::{
    CoreQuadV4BackHoistedStereo8, CoreQuadV4Block0StateStereo8, CoreQuadV4ChunkHoistedStereo8,
    StereoVec8, couple_ms_input_stereo8, prepare_alg_adaa1_endpoint_stereo8,
    step_core_quad_v4_back_hoisted_stereo8, step_core_quad_v4_back_master_hoisted_stereo8,
    step_core_quad_v4_front_hoisted_stereo8, step_core_quad_v4_phs_front_hoisted_stereo8,
};

use crate::graph::GraphBackend;
use crate::graph::oversample::CoreOversamplerMasterCold;
use crate::math::{SimdVec4, flush_recursive_state_f32};

pub(super) use prepare::{
    PreparedMicrochunkInputs, finish_transport_and_output_chunk4,
    prepare_microchunk_crossbar_and_u_sub,
};

use super::super::layout::{
    CrossbarFrame, SONA_INTERBLOCK_TILES, SONA_ULTRA_QUAD_TRAVERSAL_ORDER, SonaHotSlab,
    refresh_core_static_cache, sync_tile_cols_cache,
};
use super::core_step::{
    CoreQuadChunkAccumulators, SONA_SRC_OUTGOING_TILES, TILE_EMPTY, active_quad_and_tile_counts,
    can_fast_bypass_lin_mix, decode_core_quad_params_for, decode_g_edge_vec,
    eval_core_quad_chunk_pass_lin_bypass, tier_first_incoming_tile_mask,
};
use super::telemetry::BlockTelemetry;

const _: () = assert!(
    SONA_ULTRA_QUAD_TRAVERSAL_ORDER[8] == 3
        && SONA_ULTRA_QUAD_TRAVERSAL_ORDER[9] == 7
        && SONA_SRC_OUTGOING_TILES[3][0] == TILE_EMPTY
        && SONA_SRC_OUTGOING_TILES[7][0] == TILE_EMPTY
);

struct CoreQuadFrontSubOutputs<S, const SUB: usize> {
    tone_in: [S; SUB],
    v_eff: [S; SUB],
    adaa_prev_init: S,
}

struct QuadInputCoupleWeights<V> {
    in_mid_weight: V,
    in_side_weight: V,
    op_p_w: V,
    ph_w: V,
}

#[inline(always)]
fn couple_sub_input_weights<B: GraphBackend, const BLOCK0_PHS: bool>(
    prev_quad_in: B::Stereo8,
    u_sub_s: (f32, f32),
    crossbar_active: bool,
    cb: &CrossbarFrame<B::Vec4>,
    w: &QuadInputCoupleWeights<B::Vec4>,
) -> B::Stereo8 {
    let mut u_q = couple_ms_input_stereo8(
        if BLOCK0_PHS {
            B::Stereo8::zero()
        } else {
            prev_quad_in
        },
        u_sub_s.0,
        u_sub_s.1,
        w.in_mid_weight,
        w.in_side_weight,
    );
    if crossbar_active {
        let op_p_vec_w = cb.op_p_vec.mul(w.op_p_w);
        let op_p_s8 = B::Stereo8::from_lr(op_p_vec_w, op_p_vec_w);
        let car_s8 = B::Stereo8::from_lr(cb.car_l.mul(w.ph_w), cb.car_r.mul(w.ph_w));
        u_q = u_q.add(op_p_s8.add(car_s8));
    }
    u_q
}

#[cfg_attr(
    any(feature = "profile-stages", not(target_arch = "x86_64")),
    inline(never)
)]
#[cfg_attr(all(not(feature = "profile-stages"), target_arch = "x86_64"), inline)]
fn eval_core_quad_back_and_tiles<
    B: GraphBackend,
    const SUB: usize,
    const MASTER_BOX2: bool,
    const HAS_OUTGOING: bool,
>(
    q: usize,
    num_tiles: usize,
    slab: &mut SonaHotSlab<'_, B>,
    back: &CoreQuadV4BackHoistedStereo8<B::Stereo8>,
    front_out: &CoreQuadFrontSubOutputs<B::Stereo8, SUB>,
    acc: &mut CoreQuadChunkAccumulators<'_, B::Stereo8, SUB>,
) -> B::Stereo8 {
    let mut adaa_ep = prepare_alg_adaa1_endpoint_stereo8(front_out.adaa_prev_init);
    let mut q_out_odd = [B::Stereo8::zero(); SUB];
    let mut q_out_even = [B::Stereo8::zero(); SUB];
    let mut q_out_lru = [B::Stereo8::zero(); SUB];

    if MASTER_BOX2 {
        let cold = slab.cold_mut();
        let reg_q = &cold.core_cache.readouts[q];
        let lin_mix = cold.core_cache.lin_mix_s8[q];
        let master_os = &mut cold.master_os;
        for s in 0..SUB {
            let out = step_core_quad_v4_back_master_hoisted_stereo8::<B::Stereo8>(
                front_out.tone_in[s],
                front_out.v_eff[s],
                &mut adaa_ep,
                back,
            );
            let (box_nonlin, box_even) =
                master_os.apply_box2_quad::<B>(q, out.o_nonlin, out.e_tilde, lin_mix);
            let (eff_odd, eff_even, lru_state) =
                (box_nonlin.add(out.o_lin), box_even, out.lru_state);
            acc.pre_conv_acc[s] = acc.pre_conv_acc[s]
                .fma(eff_odd, reg_q.pre_conv_odd)
                .fma(eff_even, reg_q.pre_conv_even)
                .fma(lru_state, reg_q.pre_conv_lru);
            acc.direct_acc[s] = acc.direct_acc[s]
                .fma(eff_odd, reg_q.direct_odd)
                .fma(eff_even, reg_q.direct_even)
                .fma(lru_state, reg_q.direct_lru);
            if HAS_OUTGOING {
                q_out_odd[s] = eff_odd;
                q_out_even[s] = eff_even;
                q_out_lru[s] = lru_state;
            }
        }
    } else {
        let reg_q = &slab.cold().core_cache.readouts[q];
        for s in 0..SUB {
            let out = step_core_quad_v4_back_hoisted_stereo8::<B::Stereo8>(
                front_out.tone_in[s],
                front_out.v_eff[s],
                &mut adaa_ep,
                back,
            );
            let (eff_odd, eff_even, lru_state) = (out.o_tilde, out.e_tilde, out.lru_state);
            acc.pre_conv_acc[s] = acc.pre_conv_acc[s]
                .fma(eff_odd, reg_q.pre_conv_odd)
                .fma(eff_even, reg_q.pre_conv_even)
                .fma(lru_state, reg_q.pre_conv_lru);
            acc.direct_acc[s] = acc.direct_acc[s]
                .fma(eff_odd, reg_q.direct_odd)
                .fma(eff_even, reg_q.direct_even)
                .fma(lru_state, reg_q.direct_lru);
            if HAS_OUTGOING {
                q_out_odd[s] = eff_odd;
                q_out_even[s] = eff_even;
                q_out_lru[s] = lru_state;
            }
        }
    }

    if HAS_OUTGOING {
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
            let [w_odd_cols, w_even_cols, w_lru_cols] =
                slab.cold().core_cache.tile_cols_scaled[t_idx];
            let is_first = ((first_mask >> t_idx) & 1) != 0;
            if is_first {
                for s in 0..SUB {
                    let (od_l, od_r) = q_out_odd[s].into_lr();
                    let (t_l, t_r) = B::fma_cols4_stereo(
                        B::Vec4::zero(),
                        B::Vec4::zero(),
                        w_odd_cols,
                        od_l,
                        od_r,
                    );
                    let (ev_l, ev_r) = q_out_even[s].into_lr();
                    let (t_l, t_r) = B::fma_cols4_stereo(t_l, t_r, w_even_cols, ev_l, ev_r);
                    let (lr_l, lr_r) = q_out_lru[s].into_lr();
                    let (t_l, t_r) = B::fma_cols4_stereo(t_l, t_r, w_lru_cols, lr_l, lr_r);
                    acc.quad_in[dq][s] = B::Stereo8::from_lr(t_l, t_r);
                }
            } else {
                for s in 0..SUB {
                    let (t_l, t_r) = acc.quad_in[dq][s].into_lr();
                    let (od_l, od_r) = q_out_odd[s].into_lr();
                    let (t_l, t_r) = B::fma_cols4_stereo(t_l, t_r, w_odd_cols, od_l, od_r);
                    let (ev_l, ev_r) = q_out_even[s].into_lr();
                    let (t_l, t_r) = B::fma_cols4_stereo(t_l, t_r, w_even_cols, ev_l, ev_r);
                    let (lr_l, lr_r) = q_out_lru[s].into_lr();
                    let (t_l, t_r) = B::fma_cols4_stereo(t_l, t_r, w_lru_cols, lr_l, lr_r);
                    acc.quad_in[dq][s] = B::Stereo8::from_lr(t_l, t_r);
                }
            }
        }
    }

    adaa_ep.r
}

#[cfg_attr(feature = "profile-stages", inline(never))]
#[cfg_attr(not(feature = "profile-stages"), inline)]
fn eval_core_quad_chunk_pass<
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
    if can_fast_bypass_lin_mix(slab, q, num_tiles) {
        eval_core_quad_chunk_pass_lin_bypass::<B, BLOCK0_PHS, SUB, MASTER_BOX2, HAS_OUTGOING>(
            q, num_tiles, slab, inputs, acc,
        );
        return;
    }

    let hoisted_q = {
        let params_q = decode_core_quad_params_for::<B, BLOCK0_PHS>(slab, q);
        if BLOCK0_PHS {
            CoreQuadV4ChunkHoistedStereo8::<B::Stereo8>::from_params_phs(&params_q)
        } else {
            CoreQuadV4ChunkHoistedStereo8::<B::Stereo8>::from_params(&params_q)
        }
    };
    let couple_w = {
        let r = &slab.cold().core_cache.readouts[q];
        QuadInputCoupleWeights {
            in_mid_weight: r.in_mid_weight,
            in_side_weight: r.in_side_weight,
            op_p_w: r.op_p_w,
            ph_w: r.ph_w,
        }
    };
    let mut state_q = *slab.state_mut(q);
    let mut front_out = CoreQuadFrontSubOutputs {
        tone_in: [B::Stereo8::zero(); SUB],
        v_eff: [B::Stereo8::zero(); SUB],
        adaa_prev_init: state_q.adaa_prev,
    };

    if BLOCK0_PHS {
        let phs = if let Some(slot) = slab.block0_phs_state_mut(q) {
            *slot
        } else {
            [B::Stereo8::zero(); 2]
        };
        let mut block0_phs_state = CoreQuadV4Block0StateStereo8 {
            block: state_q,
            svf_lin_s1: phs[0],
            svf_lin_s2: phs[1],
        };
        for s in 0..SUB {
            let u_q = couple_sub_input_weights::<B, true>(
                acc.quad_in[q][s],
                inputs.u_sub[s],
                inputs.crossbar_active,
                &inputs.crossbar_sub[s],
                &couple_w,
            );
            let (tone_in, v_eff) = step_core_quad_v4_phs_front_hoisted_stereo8::<B::Stereo8>(
                u_q,
                &mut block0_phs_state,
                &hoisted_q.front,
            );
            front_out.tone_in[s] = tone_in;
            front_out.v_eff[s] = v_eff;
        }
        let next_adaa_prev = eval_core_quad_back_and_tiles::<B, SUB, MASTER_BOX2, HAS_OUTGOING>(
            q,
            num_tiles,
            slab,
            &hoisted_q.back,
            &front_out,
            acc,
        );
        block0_phs_state.block.adaa_prev = next_adaa_prev;
        *slab.state_mut(q) = block0_phs_state.block;
        if let Some(slot) = slab.block0_phs_state_mut(q) {
            *slot = [block0_phs_state.svf_lin_s1, block0_phs_state.svf_lin_s2];
        }
    } else {
        for s in 0..SUB {
            let u_q = couple_sub_input_weights::<B, false>(
                acc.quad_in[q][s],
                inputs.u_sub[s],
                inputs.crossbar_active,
                &inputs.crossbar_sub[s],
                &couple_w,
            );
            let (tone_in, v_eff) = step_core_quad_v4_front_hoisted_stereo8::<B::Stereo8>(
                u_q,
                &mut state_q,
                &hoisted_q.front,
            );
            front_out.tone_in[s] = tone_in;
            front_out.v_eff[s] = v_eff;
        }
        let next_adaa_prev = eval_core_quad_back_and_tiles::<B, SUB, MASTER_BOX2, HAS_OUTGOING>(
            q,
            num_tiles,
            slab,
            &hoisted_q.back,
            &front_out,
            acc,
        );
        state_q.adaa_prev = next_adaa_prev;
        *slab.state_mut(q) = state_q;
    }
}

#[cold]
#[inline(never)]
fn downsample_master_2x_cold<B: GraphBackend>(
    master_os: &mut CoreOversamplerMasterCold,
    sub_out: &[[f32; 4]],
) -> ([[f32; 2]; 4], [[f32; 2]; 4]) {
    let mut pre_lr = [[0.0_f32; 2]; 4];
    let mut dir_lr = [[0.0_f32; 2]; 4];
    for f in 0..4 {
        let d = master_os.downsample_2x_to_1x::<B>([sub_out[2 * f], sub_out[2 * f + 1]]);
        pre_lr[f] = [d[0], d[1]];
        dir_lr[f] = [d[2], d[3]];
    }
    (pre_lr, dir_lr)
}

#[cfg_attr(
    any(feature = "profile-stages", not(target_arch = "x86_64")),
    inline(never)
)]
#[cfg_attr(all(not(feature = "profile-stages"), target_arch = "x86_64"), inline)]
fn eval_core_quads_quad_major_tier<
    B: GraphBackend,
    const SUB: usize,
    const QUADS: usize,
    const NUM_TILES: usize,
    const MASTER_BOX2: bool,
>(
    slab: &mut SonaHotSlab<'_, B>,
    inputs: &PreparedMicrochunkInputs<B::Vec4>,
    tel: &mut BlockTelemetry,
) -> ([[f32; 2]; 4], [[f32; 2]; 4]) {
    if !slab.cold().core_cache.valid_static {
        refresh_core_static_cache(slab);
    }
    if MASTER_BOX2 {
        let g_edge = decode_g_edge_vec(slab);
        let new_bits = [
            g_edge[0].to_bits(),
            g_edge[1].to_bits(),
            g_edge[2].to_bits(),
            g_edge[3].to_bits(),
            g_edge[4].to_bits(),
            g_edge[5].to_bits(),
        ];
        if new_bits != slab.cold().core_cache.tile_g_edge_bits {
            sync_tile_cols_cache(slab, NUM_TILES, &g_edge);
        }
    } else if slab.lite.g_edge_eff_fp16 != slab.cold().core_cache.tile_g_edge_fp16 {
        let g_edge = decode_g_edge_vec(slab);
        sync_tile_cols_cache(slab, NUM_TILES, &g_edge);
    }

    let mut quad_in = [[B::Stereo8::zero(); SUB]; QUADS];
    let mut pre_conv_acc = [B::Stereo8::zero(); SUB];
    let mut direct_acc = [B::Stereo8::zero(); SUB];
    {
        let mut acc = CoreQuadChunkAccumulators {
            quad_in: &mut quad_in,
            pre_conv_acc: &mut pre_conv_acc,
            direct_acc: &mut direct_acc,
        };
        if QUADS == 4 {
            eval_core_quad_chunk_pass::<B, true, SUB, MASTER_BOX2, true>(
                0, NUM_TILES, slab, inputs, &mut acc,
            );
            eval_core_quad_chunk_pass::<B, false, SUB, MASTER_BOX2, true>(
                1, NUM_TILES, slab, inputs, &mut acc,
            );
            eval_core_quad_chunk_pass::<B, false, SUB, MASTER_BOX2, true>(
                2, NUM_TILES, slab, inputs, &mut acc,
            );
            eval_core_quad_chunk_pass::<B, false, SUB, MASTER_BOX2, false>(
                3, NUM_TILES, slab, inputs, &mut acc,
            );
        } else {
            for &q in &SONA_ULTRA_QUAD_TRAVERSAL_ORDER[..3] {
                if q < QUADS {
                    eval_core_quad_chunk_pass::<B, true, SUB, MASTER_BOX2, true>(
                        q, NUM_TILES, slab, inputs, &mut acc,
                    );
                }
            }
            for &q in &SONA_ULTRA_QUAD_TRAVERSAL_ORDER[3..8] {
                if q < QUADS {
                    eval_core_quad_chunk_pass::<B, false, SUB, MASTER_BOX2, true>(
                        q, NUM_TILES, slab, inputs, &mut acc,
                    );
                }
            }
            for &q in &SONA_ULTRA_QUAD_TRAVERSAL_ORDER[8..] {
                if q < QUADS {
                    eval_core_quad_chunk_pass::<B, false, SUB, MASTER_BOX2, false>(
                        q, NUM_TILES, slab, inputs, &mut acc,
                    );
                }
            }
        }
    }

    let pole = slab.lite.hp_lp_pole;
    let one_m_p = 1.0 - pole;
    let [mut lp_l, mut lp_r] = slab.lite.hp_lp_state;
    let rg = slab.cold().core_cache.ro_gains;
    let mut sub_out = [[0.0_f32; 4]; SUB];
    for s in 0..SUB {
        let (pl, pr) = pre_conv_acc[s].into_lr();
        let (dl, dr) = direct_acc[s].into_lr();
        let (pre_l, pre_r) = pl.horizontal_sum_pair(pr);
        let (dir_l, dir_r) = dl.horizontal_sum_pair(dr);
        lp_l = flush_recursive_state_f32(pole * lp_l + one_m_p * inputs.u_sub[s].0);
        lp_r = flush_recursive_state_f32(pole * lp_r + one_m_p * inputs.u_sub[s].1);
        let (hp_l, hp_r) = (inputs.u_sub[s].0 - lp_l, inputs.u_sub[s].1 - lp_r);
        sub_out[s] = [
            pre_l + rg[0] * inputs.u_sub[s].0 + rg[2] * hp_l,
            pre_r + rg[1] * inputs.u_sub[s].1 + rg[3] * hp_r,
            dir_l + rg[4] * inputs.u_sub[s].0 + rg[6] * hp_l,
            dir_r + rg[5] * inputs.u_sub[s].1 + rg[7] * hp_r,
        ];
    }
    slab.lite.hp_lp_state = [lp_l, lp_r];

    let (pre_lr, dir_lr) = match (inputs.is_master, inputs.m_core) {
        (false, 2) => {
            let mut pre = [[0.0_f32; 2]; 4];
            let mut dir = [[0.0_f32; 2]; 4];
            for f in 0..4 {
                let d = slab
                    .lite
                    .live_os
                    .downsample_4ch::<B>(sub_out[2 * f], sub_out[2 * f + 1]);
                pre[f] = [d[0], d[1]];
                dir[f] = [d[2], d[3]];
            }
            (pre, dir)
        }
        (true, 4) => {
            let mut pre = [[0.0_f32; 2]; 4];
            let mut dir = [[0.0_f32; 2]; 4];
            for f in 0..4 {
                let b = 4 * f;
                let d = slab.cold_mut().master_os.downsample_4x_to_1x::<B>([
                    sub_out[b],
                    sub_out[b + 1],
                    sub_out[b + 2],
                    sub_out[b + 3],
                ]);
                pre[f] = [d[0], d[1]];
                dir[f] = [d[2], d[3]];
            }
            (pre, dir)
        }
        (true, 2) => downsample_master_2x_cold::<B>(&mut slab.cold_mut().master_os, &sub_out),
        _ => {
            let mut pre = [[0.0_f32; 2]; 4];
            let mut dir = [[0.0_f32; 2]; 4];
            for f in 0..4 {
                pre[f] = [sub_out[f][0], sub_out[f][1]];
                dir[f] = [sub_out[f][2], sub_out[f][3]];
            }
            (pre, dir)
        }
    };
    tel.last_s2_dir = [pre_lr[3][0], pre_lr[3][1], dir_lr[3][0], dir_lr[3][1]];
    (pre_lr, dir_lr)
}

#[inline]
fn dispatch_tier<B: GraphBackend, const SUB: usize, const MASTER_BOX2: bool>(
    num_quads: usize,
    slab: &mut SonaHotSlab<'_, B>,
    inputs: &PreparedMicrochunkInputs<B::Vec4>,
    tel: &mut BlockTelemetry,
) -> ([[f32; 2]; 4], [[f32; 2]; 4]) {
    match num_quads {
        4 => eval_core_quads_quad_major_tier::<B, SUB, 4, 5, MASTER_BOX2>(slab, inputs, tel),
        6 => eval_core_quads_quad_major_tier::<B, SUB, 6, 13, MASTER_BOX2>(slab, inputs, tel),
        8 => eval_core_quads_quad_major_tier::<B, SUB, 8, 24, MASTER_BOX2>(slab, inputs, tel),
        _ => eval_core_quads_quad_major_tier::<B, SUB, 10, 37, MASTER_BOX2>(slab, inputs, tel),
    }
}

#[cold]
#[inline(never)]
fn eval_core_quads_quad_major_cold<B: GraphBackend>(
    num_quads: usize,
    slab: &mut SonaHotSlab<'_, B>,
    inputs: &PreparedMicrochunkInputs<B::Vec4>,
    tel: &mut BlockTelemetry,
) -> ([[f32; 2]; 4], [[f32; 2]; 4]) {
    match (inputs.num_sub, inputs.is_master && inputs.m_core == 4) {
        (16, true) => dispatch_tier::<B, 16, true>(num_quads, slab, inputs, tel),
        (8, true) => dispatch_tier::<B, 8, true>(num_quads, slab, inputs, tel),
        (4, false) => dispatch_tier::<B, 4, false>(num_quads, slab, inputs, tel),
        (4, true) => dispatch_tier::<B, 4, true>(num_quads, slab, inputs, tel),
        (_, true) => dispatch_tier::<B, 16, true>(num_quads, slab, inputs, tel),
        (_, false) => dispatch_tier::<B, 16, false>(num_quads, slab, inputs, tel),
    }
}

/// Evaluates all active `CoreQuad`s in quad-major order (`q` outer in topological Matryoshka order,
/// `s in 0..num_sub` inner in registers), applies `hp_lp` + `ro_gains` and optional `OS2X`
/// downsampling, and updates `tel.last_s2_dir`.
#[inline]
pub(super) fn eval_core_quads_quad_major<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    inputs: &PreparedMicrochunkInputs<B::Vec4>,
    tel: &mut BlockTelemetry,
) -> ([[f32; 2]; 4], [[f32; 2]; 4]) {
    let (num_quads, _) = active_quad_and_tile_counts(slab.lite.tier);
    if inputs.num_sub == 8 && !(inputs.is_master && inputs.m_core == 4) {
        dispatch_tier::<B, 8, false>(num_quads, slab, inputs, tel)
    } else {
        eval_core_quads_quad_major_cold(num_quads, slab, inputs, tel)
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use crate::bin::{
        Arena1FullDeltaWire, Arena2ProDeltaWire, Arena3UltraDeltaWire, ControlClampDescriptorWire,
        DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT, DNBN_FLAG_WET_POLARITY_INV,
        DnamBinBuildInput, DnamBinView, SONA_META_GRA_CONTROL_BUS, SONA_META_OS_EXT_PRESENT,
        SONA_META_OS2X, SONA_META_SENSORY_QUAD, encode_dnam_bin_into,
    };
    use crate::graph::GraphBackend;
    use crate::graph::slab::hydrate::hydrate_slab_owned;
    use crate::graph::slab::hydrate::lifecycle::switch_tier;
    use crate::math::{DefaultMathBackend, ScalarBackend, f32_to_fp16};
    use crate::types::Tier;
    use dnam_kernels::{KernelVec4, StereoVec8};
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::{F32, U16, U32};

    fn build_rich_parity_bin(single_input: bool, mono_out: bool) -> ([u8; 32_768], usize) {
        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        let meta_flags = SONA_META_OS2X
            | SONA_META_SENSORY_QUAD
            | SONA_META_OS_EXT_PRESENT
            | SONA_META_GRA_CONTROL_BUS;
        a0.crossbar.sona_meta_flags = U32::new(meta_flags);
        a0.crossbar.cell_desc.cell_flags = U32::new(meta_flags);
        a0.crossbar.cell_desc.tier_flags = U16::new(0x000F);
        a0.crossbar.cell_desc.oversample_factor = U16::new(2);
        a0.crossbar.crossbar_op_gains_fp16 =
            [U16::new(f32_to_fp16(0.35)), U16::new(f32_to_fp16(-0.25))];
        a0.crossbar.op_n_pre_base.gamma_bc = F32::new(0.4);
        a0.crossbar.op_n_pre_base.zoh_hold_depth = F32::new(0.3);
        a0.crossbar.op_n_pre_base.beta_q_fp16 = U16::new(f32_to_fp16(0.8));
        a0.crossbar.phasor_freq_hz = [110.0, 220.0, 330.0, 440.0].map(F32::new);
        a0.crossbar.carrier_basis_w_fp16 = [
            [0.2, -0.1, 0.15, 0.05].map(|v| U16::new(f32_to_fp16(v))),
            [-0.1, 0.25, -0.05, 0.1].map(|v| U16::new(f32_to_fp16(v))),
            [0.05, 0.1, 0.2, -0.15].map(|v| U16::new(f32_to_fp16(v))),
        ];
        a0.crossbar.sense_svf_g = [0.05, 0.2, 0.8, 2.5].map(F32::new);
        a0.crossbar.sense_svf_k_fp16 = [0.6, 0.7, 0.8, 1.1].map(|v| U16::new(f32_to_fp16(v)));
        a0.crossbar.sense_in_l_fp16 = [1.0, 0.5, 0.5, 0.0].map(|v| U16::new(f32_to_fp16(v)));
        a0.crossbar.sense_in_r_fp16 = [0.0, 0.5, -0.5, 1.0].map(|v| U16::new(f32_to_fp16(v)));
        a0.crossbar.sense_tone_lp_fp16 = [U16::new(f32_to_fp16(0.8)); 4];
        a0.crossbar.sense_tone_bp_fp16 = [U16::new(f32_to_fp16(0.3)); 4];
        a0.crossbar.sense_tone_hp_fp16 = [U16::new(f32_to_fp16(-0.2)); 4];
        a0.crossbar.sense_lru_alpha_rel = [0.98, 0.95, 0.91, 0.85].map(F32::new);
        a0.crossbar.sense_lru_alpha_atk = [0.2, 0.35, 0.5, 0.7].map(F32::new);
        a0.crossbar.sense_lru_kappa_fp16 = [U16::new(f32_to_fp16(0.25)); 4];
        a0.crossbar.sense_vca_w_fp16 = [0.4, -0.3, 0.2, 0.1].map(|v| U16::new(f32_to_fp16(v)));

        for q in 0..4 {
            a0.core_quads[q].in_mid_weight_fp16 =
                [0.4, 0.2, -0.1, 0.3].map(|v| U16::new(f32_to_fp16(v)));
            a0.core_quads[q].svf_g = [0.15, 0.3, 0.6, 1.2].map(F32::new);
            a0.core_quads[q].svf_k_fp16 = [U16::new(f32_to_fp16(0.7)); 4];
            a0.core_quads[q].adaa_drive_fp16 = [U16::new(f32_to_fp16(0.5)); 4];
            a0.core_quads[q].lru_alpha_rel = [F32::new(0.95); 4];
            a0.core_quads[q].lru_alpha_atk = [F32::new(0.25); 4];
            a0.core_quads[q].lru_kappa_fp16 = [U16::new(f32_to_fp16(0.2)); 4];
            a0.core_quads[q].c_lp_fp16 = [U16::new(f32_to_fp16(0.5)); 4];
            a0.core_quads[q].c_u_fp16 = [U16::new(f32_to_fp16(0.7)); 4];
            a0.core_quads[q].wavefolder_mix_fp16 = [U16::new(f32_to_fp16(0.15)); 4];
        }
        for t in 0..5 {
            a0.tiles[t].w_odd_4x4 = [[F32::new(0.08); 4]; 4];
            a0.tiles[t].w_even_4x4_fp16 = [[U16::new(f32_to_fp16(0.04)); 4]; 4];
            a0.tiles[t].w_lru_4x4_fp16 = [[U16::new(f32_to_fp16(0.03)); 4]; 4];
        }
        a0.linear_readout_lite.direct_s2_u_gain = [F32::new(0.6), F32::new(0.4)];
        a0.linear_readout_lite.w_ro_fp16 = [U16::new(f32_to_fp16(0.18)); 208];
        for i in 0..32 {
            a0.conv_fir_lite.fir_l[i] = F32::new(((i as f32) + 1.0) * 0.0025);
            a0.conv_fir_lite.fir_r[i] = F32::new(-((i as f32) + 1.0) * 0.002);
        }
        a0.conv_kautz_lite[0].r_low = [F32::new(0.75); 4];
        a0.conv_kautz_lite[0].onset_delay_samp = [U16::new(0); 4];
        a0.conv_kautz_lite[0].c_cross_fp16 = [U16::new(0); 4];
        a0.conv_kautz_lite[0].theta = [F32::new(0.25); 4];
        a0.conv_kautz_lite[0].b_gamma = [F32::new(0.2); 4];
        a0.conv_kautz_lite[0].c_re_l = [F32::new(0.3); 4];
        a0.conv_kautz_lite[0].c_re_r = [F32::new(-0.25); 4];
        a0.transport_lite.delay_samples = [12.0, 17.0, 23.0, 31.0].map(F32::new);
        a0.transport_lite.g_loop = F32::new(0.35);
        a0.transport_lite.input_gains_fp16 = [U16::new(f32_to_fp16(0.25)); 4];
        a0.transport_lite.wet_tap_l_fp16 = [U16::new(f32_to_fp16(0.2)); 4];
        a0.transport_lite.wet_tap_r_fp16 = [U16::new(f32_to_fp16(0.2)); 4];
        a0.control_bus_lite.tank_dry_mix_fp16 = U16::new(f32_to_fp16(0.85));
        a0.control_bus_lite.lfo_dphi_train = [F32::new(0.004), F32::new(0.009)];
        a0.control_bus_lite.w_ctrl[0][0] = F32::new(0.12);
        a0.control_bus_lite.w_ctrl[15][8] = F32::new(0.05);

        let mut a1 = Arena1FullDeltaWire::new_zeroed();
        a1.core_quads[0] = a0.core_quads[0];
        a1.core_quads[1] = a0.core_quads[1];
        a1.transport_full = a0.transport_lite;
        a1.transport_full.delay_samples = [19.0, 29.0, 37.0, 41.0].map(F32::new);

        let mut a2 = Arena2ProDeltaWire::new_zeroed();
        a2.core_quads[0] = a0.core_quads[0];
        a2.core_quads[1] = a0.core_quads[1];
        a2.transport_pro[0] = a0.transport_lite;
        a2.transport_pro[0].delay_samples = [21.0, 33.0, 43.0, 53.0].map(F32::new);

        let mut a3 = Arena3UltraDeltaWire::new_zeroed();
        a3.core_quads[0] = a0.core_quads[0];
        a3.core_quads[1] = a0.core_quads[1];
        a3.transport_ultra[0] = a0.transport_lite;
        a3.transport_ultra[0].delay_samples = [25.0, 35.0, 47.0, 59.0].map(F32::new);

        let ctrl_desc = [ControlClampDescriptorWire::new_zeroed()];
        let mut flags = if mono_out { 0 } else { DNBN_FLAG_STEREO_OUT };
        if single_input {
            flags |= DNBN_FLAG_SINGLE_INPUT;
        }
        flags |= DNBN_FLAG_WET_POLARITY_INV;

        let input = DnamBinBuildInput {
            reference_sample_rate_hz: 48_000,
            header_flags: flags,
            ext_ring_pow2_frames: 0,
            ext_ring_lines: 0,
            ext_ring_format: 0,
            declared_max_delay_48k: 128,
            dc_blocker_pole_5hz: crate::math::TANK_DC_BLOCKER_48K_F32,
            tail_time_ms: 100.0,
            ro_pole_48k: 0.99,
            switch_xfade_samples: 48,
            content_hash_prefix: [0; 8],
            controls: &ctrl_desc,
            cp1_overflow: &[],
            tsyn: &[],
            cext: None,
            arena0: &a0,
            arena1: Some(&a1),
            arena2: Some(&a2),
            arena3: Some(&a3),
        };
        let mut buf = [0_u8; 32_768];
        let n = encode_dnam_bin_into(&input, &mut buf).unwrap();
        (buf, n)
    }

    fn verify_block_vs_step_frame_zero_ulp<B: GraphBackend>(
        tier: Tier,
        master: bool,
        single_input: bool,
        mono_out: bool,
        trigger_xfade: bool,
    ) {
        let (bin, bin_len) = build_rich_parity_bin(single_input, mono_out);
        let view = DnamBinView::parse(&bin[..bin_len]).unwrap();

        let init_tier = if trigger_xfade { Tier::Ultra } else { tier };
        let mut slab_a = hydrate_slab_owned::<B>(&view, init_tier, 48_000.0, master).unwrap();
        let mut slab_b = hydrate_slab_owned::<B>(&view, init_tier, 48_000.0, master).unwrap();

        if trigger_xfade && tier != Tier::Ultra {
            switch_tier(&mut slab_a, tier).unwrap();
            switch_tier(&mut slab_b, tier).unwrap();
            assert!(slab_a.xfade_active());
        }
        assert!(slab_a.os2x());

        // 53 frames: exercises multiple 16-frame 3 kHz ticks, 4-frame microchunks, and peel.
        let mut in_l = [0.0_f32; 53];
        let mut in_r = [0.0_f32; 53];
        for i in 0..53 {
            in_l[i] = ((i as f32) * 0.13 - 2.5) * 0.2;
            in_r[i] = ((i as f32) * -0.09 + 1.4) * 0.2;
        }
        let (mut out_a_l, mut out_a_r) = ([0.0_f32; 53], [0.0_f32; 53]);
        let (mut out_b_l, mut out_b_r) = ([0.0_f32; 53], [0.0_f32; 53]);

        slab_a
            .process_block(&in_l, &in_r, &mut out_a_l, &mut out_a_r)
            .unwrap();
        for i in 0..53 {
            let (bl, br) = super::super::step_frame_sona(&mut slab_b, in_l[i], in_r[i]).unwrap();
            out_b_l[i] = bl;
            out_b_r[i] = br;
        }

        for i in 0..53 {
            assert_eq!(out_a_l[i].to_bits(), out_b_l[i].to_bits());
            assert_eq!(out_a_r[i].to_bits(), out_b_r[i].to_bits());
        }
        assert_eq!(
            slab_a.cold().last_in.map(f32::to_bits),
            slab_b.cold().last_in.map(f32::to_bits)
        );
        assert_eq!(
            slab_a.cold().last_s2_dir.map(f32::to_bits),
            slab_b.cold().last_s2_dir.map(f32::to_bits)
        );
        assert_eq!(
            slab_a.cold().last_core_lr.map(f32::to_bits),
            slab_b.cold().last_core_lr.map(f32::to_bits)
        );
        assert_eq!(
            slab_a.cold().last_transport_wet_lr.map(f32::to_bits),
            slab_b.cold().last_transport_wet_lr.map(f32::to_bits)
        );
        assert_eq!(slab_a.cold().xfade_rem, slab_b.cold().xfade_rem);
        assert_eq!(slab_a.xfade_active(), slab_b.xfade_active());
    }

    #[test]
    fn test_quad_major_microchunk_zero_ulp_parity_all_tiers_and_modes() {
        for &tier in &[Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra] {
            verify_block_vs_step_frame_zero_ulp::<ScalarBackend>(tier, false, false, false, false);
            verify_block_vs_step_frame_zero_ulp::<DefaultMathBackend>(
                tier, false, false, false, false,
            );
            verify_block_vs_step_frame_zero_ulp::<DefaultMathBackend>(
                tier, true, false, false, false,
            );
        }
        // Exercise xfade_active, mono_out, and single_input.
        verify_block_vs_step_frame_zero_ulp::<DefaultMathBackend>(
            Tier::Lite,
            false,
            true,
            true,
            true,
        );
    }

    #[test]
    fn test_quad_major_lin_mix_one_bypass_parity_and_transitions() {
        let (bin, bin_len) = build_rich_parity_bin(false, false);
        let view = DnamBinView::parse(&bin[..bin_len]).expect("parse test bin");
        let fp16_one = f32_to_fp16(1.0);
        let fp16_half = f32_to_fp16(0.5);
        let fp16_lru = f32_to_fp16(0.03);

        for &is_master in &[false, true] {
            let (mut slab_a, mut slab_b) = (
                hydrate_slab_owned::<DefaultMathBackend>(&view, Tier::Lite, 48_000.0, is_master)
                    .expect("slab a"),
                hydrate_slab_owned::<DefaultMathBackend>(&view, Tier::Lite, 48_000.0, is_master)
                    .expect("slab b"),
            );
            for slab in [&mut slab_a, &mut slab_b] {
                for q in 0..4 {
                    let qh = slab.core_quad_hot_mut(q);
                    qh.lin_mix_fp16 = [fp16_one; 4];
                    qh.d_pre_fp16 = [0; 4];
                    qh.se_d_bus_fp16 = [0; 4];
                    let ro = slab.readout_hot_mut(q);
                    ro.pre_conv_lru_l_fp16 = [0; 4];
                    ro.pre_conv_lru_r_fp16 = [0; 4];
                    ro.direct_lru_l_fp16 = [0; 4];
                    ro.direct_lru_r_fp16 = [0; 4];
                }
                for t in 0..5 {
                    slab.tile_hot_mut(t).w_lru_4x4_fp16 = [[0; 4]; 4];
                }
                super::super::core_step::lin_bypass::refresh_quad_lin_bypass_mask(slab);
                super::refresh_core_static_cache(slab);
            }
            assert!(super::can_fast_bypass_lin_mix(&slab_a, 0, 5));
            assert!(super::can_fast_bypass_lin_mix(&slab_a, 1, 5));

            let in_l = [0.35_f32; 16];
            let in_r = [-0.25_f32; 16];
            let (mut out_al, mut out_ar) = ([0.0_f32; 16], [0.0_f32; 16]);
            slab_a
                .process_block(&in_l, &in_r, &mut out_al, &mut out_ar)
                .expect("block");
            for i in 0..16 {
                let (bl, br) =
                    super::super::step_frame_sona(&mut slab_b, in_l[i], in_r[i]).expect("frame");
                assert_eq!(out_al[i].to_bits(), bl.to_bits());
                assert_eq!(out_ar[i].to_bits(), br.to_bits());
            }
            for q in 0..4 {
                let (lru_al, lru_ar) = slab_a.state_mut(q).lru_v.into_lr();
                let (adaa_al, adaa_ar) = slab_a.state_mut(q).adaa_prev.into_lr();
                assert_eq!(lru_al.to_array().map(f32::to_bits), [0; 4]);
                assert_eq!(lru_ar.to_array().map(f32::to_bits), [0; 4]);
                assert_eq!(adaa_al.to_array().map(f32::to_bits), [0; 4]);
                assert_eq!(adaa_ar.to_array().map(f32::to_bits), [0; 4]);
                let (sa_l, sa_r) = slab_a.state_mut(q).svf_s1.into_lr();
                let (sb_l, sb_r) = slab_b.state_mut(q).svf_s1.into_lr();
                assert_eq!(
                    sa_l.to_array().map(f32::to_bits),
                    sb_l.to_array().map(f32::to_bits)
                );
                assert_eq!(
                    sa_r.to_array().map(f32::to_bits),
                    sb_r.to_array().map(f32::to_bits)
                );
                if is_master {
                    assert_eq!(slab_a.cold().master_os.box2_prev_quad[q], [[0.0; 4]; 4]);
                }
            }

            for slab in [&mut slab_a, &mut slab_b] {
                slab.core_quad_hot_mut(0).lin_mix_fp16 = [fp16_half; 4];
                slab.tile_hot_mut(1).w_lru_4x4_fp16[0][0] = fp16_lru;
                super::super::core_step::lin_bypass::refresh_quad_lin_bypass_mask(slab);
                super::refresh_core_static_cache(slab);
            }
            assert!(!super::can_fast_bypass_lin_mix(&slab_a, 0, 5));
            assert!(!super::can_fast_bypass_lin_mix(&slab_a, 1, 5));
            slab_a
                .process_block(&in_l, &in_r, &mut out_al, &mut out_ar)
                .expect("block2");
            for i in 0..16 {
                let (bl, br) =
                    super::super::step_frame_sona(&mut slab_b, in_l[i], in_r[i]).expect("frame2");
                assert_eq!(out_al[i].to_bits(), bl.to_bits());
                assert_eq!(out_ar[i].to_bits(), br.to_bits());
            }
        }
    }
}
