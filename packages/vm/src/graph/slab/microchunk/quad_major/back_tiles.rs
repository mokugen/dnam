//! Back-stage (`AlgADAA1` + `ParaLRU` + `Master Box2`) and inter-block tile accumulation for
//! quad-major microchunk execution (`#![no_std]`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use dnam_kernels::{
    CoreQuadV4BackHoistedStereo8, StereoVec8, eval_core_quad_v4_back_chunk_live_stereo8,
    eval_core_quad_v4_back_chunk_master_stereo8,
};

use crate::graph::GraphBackend;
use crate::math::SimdVec4;

use super::super::super::layout::{SONA_INTERBLOCK_TILES, SonaHotSlab};
use super::super::core_step::{
    CoreQuadChunkAccumulators, SONA_SRC_OUTGOING_TILES, TILE_EMPTY, tier_first_incoming_tile_mask,
};

pub(super) struct CoreQuadFrontSubOutputs<S, const SUB: usize> {
    pub(super) tone_in: [S; SUB],
    pub(super) v_eff: [S; SUB],
    pub(super) adaa_prev_init: S,
}

#[cfg_attr(
    any(feature = "profile-stages", not(target_arch = "x86_64")),
    inline(never)
)]
#[cfg_attr(all(not(feature = "profile-stages"), target_arch = "x86_64"), inline)]
pub(super) fn eval_core_quad_back_and_tiles<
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
    let mut q_out_odd = [B::Stereo8::zero(); SUB];
    let mut q_out_even = [B::Stereo8::zero(); SUB];

    let next_adaa_prev = if MASTER_BOX2 {
        let mut out_nonlin = [B::Stereo8::zero(); SUB];
        let mut out_lin = [B::Stereo8::zero(); SUB];
        let mut out_even = [B::Stereo8::zero(); SUB];
        let next_prev = eval_core_quad_v4_back_chunk_master_stereo8::<B::Stereo8, SUB>(
            &front_out.tone_in,
            &front_out.v_eff,
            front_out.adaa_prev_init,
            back,
            &mut out_nonlin,
            &mut out_lin,
            &mut out_even,
        );
        let cold = slab.cold_mut();
        let lin_mix = cold.core_cache.lin_mix_s8[q];
        let master_os = &mut cold.master_os;
        for s in 0..SUB {
            let (box_nonlin, box_even) =
                master_os.apply_box2_quad::<B>(q, out_nonlin[s], out_even[s], lin_mix);
            q_out_odd[s] = box_nonlin.add(out_lin[s]);
            q_out_even[s] = box_even;
        }
        next_prev
    } else {
        eval_core_quad_v4_back_chunk_live_stereo8::<B::Stereo8, SUB>(
            &front_out.tone_in,
            &front_out.v_eff,
            front_out.adaa_prev_init,
            back,
            &mut q_out_odd,
            &mut q_out_even,
        )
    };

    let reg_q = &slab.cold().core_cache.readouts[q];
    let (pre_odd, pre_even, pre_lru) =
        (reg_q.pre_conv_odd, reg_q.pre_conv_even, reg_q.pre_conv_lru);
    for s in 0..SUB {
        acc.pre_conv_acc[s] = acc.pre_conv_acc[s]
            .fma(q_out_odd[s], pre_odd)
            .fma(q_out_even[s], pre_even)
            .fma(front_out.v_eff[s], pre_lru);
    }
    let (dir_odd, dir_even, dir_lru) = (reg_q.direct_odd, reg_q.direct_even, reg_q.direct_lru);
    for s in 0..SUB {
        acc.direct_acc[s] = acc.direct_acc[s]
            .fma(q_out_odd[s], dir_odd)
            .fma(q_out_even[s], dir_even)
            .fma(front_out.v_eff[s], dir_lru);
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
                    let (lr_l, lr_r) = front_out.v_eff[s].into_lr();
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
                    let (lr_l, lr_r) = front_out.v_eff[s].into_lr();
                    let (t_l, t_r) = B::fma_cols4_stereo(t_l, t_r, w_lru_cols, lr_l, lr_r);
                    acc.quad_in[dq][s] = B::Stereo8::from_lr(t_l, t_r);
                }
            }
        }
    }

    next_adaa_prev
}
