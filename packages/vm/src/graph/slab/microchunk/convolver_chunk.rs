//! Batched `4`-frame `ModalConvolver` FIR shift-by-4 + register-cached `KautzStereoBank4`
//! evaluation (`#![no_std]`, `#![forbid(unsafe_code)]`, `0-ULP` parity vs 4× `step_convolver_frame`).

#![forbid(unsafe_code)]

use dnam_kernels::canonicalize_zero_f32_bits;

use crate::graph::GraphBackend;
use crate::graph::convolver::high_sr::{
    ER_SPARSE_RING_CAP, ER_SPARSE_RING_MASK, ErSparseRingView, step_er_sparse_and_kautz_onsets,
};
use crate::graph::convolver::kautz::{MAX_KAUTZ_BANKS, step_kautz_quad_lanes_stereo8};
use crate::graph::convolver::{CONVOLVER_SEG_TAPS, CONVOLVER_WORK_LEN};
use crate::math::{SimdVec4, flush_recursive_state_f32};
use crate::types::Tier;

use super::super::layout::cache::ErTapDecoded;
use super::super::layout::{SonaHotSlab, refresh_core_static_cache};

const CONVOLVER_LITE_WORK_LEN: usize = 36;

#[inline(always)]
fn block16_to_4x4(b: &[f32; 16]) -> [[f32; 4]; 4] {
    let (c, _) = b.as_chunks::<4>();
    [c[0], c[1], c[2], c[3]]
}

#[inline(always)]
fn slice16_to_4x4(s: &[f32]) -> [[f32; 4]; 4] {
    [
        [s[0], s[1], s[2], s[3]],
        [s[4], s[5], s[6], s[7]],
        [s[8], s[9], s[10], s[11]],
        [s[12], s[13], s[14], s[15]],
    ]
}

#[inline(always)]
fn shift_hist_and_carry<const N: usize>(hist: &mut [f32; N], carry_in: f32) -> f32 {
    let carry_out = hist[N - 1];
    hist.copy_within(0..N - 1, 1);
    hist[0] = carry_in;
    carry_out
}

#[inline(always)]
fn decode_fir_seg_fp16<B: GraphBackend>(seg: &[[u16; 4]; 4]) -> [[f32; 4]; 4] {
    [
        B::fp16x4_to_vec4(&seg[0]).to_array(),
        B::fp16x4_to_vec4(&seg[1]).to_array(),
        B::fp16x4_to_vec4(&seg[2]).to_array(),
        B::fp16x4_to_vec4(&seg[3]).to_array(),
    ]
}

#[inline(always)]
fn accum_fir_segs_fp16<B: GraphBackend>(
    acc_l: &mut f32,
    acc_r: &mut f32,
    wl_segs: &[[[u16; 4]; 4]],
    wr_segs: &[[[u16; 4]; 4]],
    hl_blocks: &[[f32; 16]],
    hr_blocks: &[[f32; 16]],
) {
    for (((wl, wr), hl), hr) in wl_segs.iter().zip(wr_segs).zip(hl_blocks).zip(hr_blocks) {
        let dl = decode_fir_seg_fp16::<B>(wl);
        let dr = decode_fir_seg_fp16::<B>(wr);
        let xl = block16_to_4x4(hl);
        let xr = block16_to_4x4(hr);
        let (sl, sr) = B::dot16_stereo(&dl, &dr, &xl, &xr);
        *acc_l += sl;
        *acc_r += sr;
    }
}

#[inline(always)]
fn accum_fir_work_segs<B: GraphBackend>(
    acc_l: &mut f32,
    acc_r: &mut f32,
    wl_segs: &[[[f32; 4]; 4]],
    wr_segs: &[[[f32; 4]; 4]],
    work_l: &[f32],
    work_r: &[f32],
) {
    for (seg, (wl, wr)) in wl_segs.iter().zip(wr_segs).enumerate() {
        let off = seg * CONVOLVER_SEG_TAPS;
        let xl = slice16_to_4x4(&work_l[off..off + CONVOLVER_SEG_TAPS]);
        let xr = slice16_to_4x4(&work_r[off..off + CONVOLVER_SEG_TAPS]);
        let (sl, sr) = B::dot16_stereo(wl, wr, &xl, &xr);
        *acc_l += sl;
        *acc_r += sr;
    }
}

/// Steps one frame of `ModalConvolver v4` Early FIR (`fp16` / off-`48 kHz` Kaiser), `ErSparseBank`
/// (`8` / `16` taps over `1,024`-sample ring), and per-pair `KautzStereoBank4`s (peel / 1-frame path).
#[cfg_attr(feature = "profile-stages", inline(never))]
#[cfg_attr(not(feature = "profile-stages"), inline(always))]
pub(super) fn step_convolver_frame<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    pre_l: f32,
    pre_r: f32,
) -> (f32, f32) {
    let tier = slab.lite.tier;
    let early = if slab.cold_fir_ext() {
        slab.cold.as_mut_slice()[0]
            .convolver_fir_ext
            .step_frame(pre_l, pre_r)
            .0
    } else {
        let c_lite_l =
            shift_hist_and_carry(&mut slab.lite.fir_hist_l, flush_recursive_state_f32(pre_l));
        let c_lite_r =
            shift_hist_and_carry(&mut slab.lite.fir_hist_r, flush_recursive_state_f32(pre_r));

        let mut early_l = 0.0_f32;
        let mut early_r = 0.0_f32;
        accum_fir_segs_fp16::<B>(
            &mut early_l,
            &mut early_r,
            &slab.lite.fir_weights_l,
            &slab.lite.fir_weights_r,
            slab.lite.fir_hist_l.as_chunks::<16>().0,
            slab.lite.fir_hist_r.as_chunks::<16>().0,
        );
        if tier >= Tier::Full {
            let c_full_l = shift_hist_and_carry(&mut slab.full_delta.fir_hist_l_full, c_lite_l);
            let c_full_r = shift_hist_and_carry(&mut slab.full_delta.fir_hist_r_full, c_lite_r);
            accum_fir_segs_fp16::<B>(
                &mut early_l,
                &mut early_r,
                &slab.full_delta.fir_weights_l_full,
                &slab.full_delta.fir_weights_r_full,
                core::slice::from_ref(&slab.full_delta.fir_hist_l_full),
                core::slice::from_ref(&slab.full_delta.fir_hist_r_full),
            );
            if tier >= Tier::Pro {
                let c_pro_l = shift_hist_and_carry(&mut slab.pro_delta.fir_hist_l_pro, c_full_l);
                let c_pro_r = shift_hist_and_carry(&mut slab.pro_delta.fir_hist_r_pro, c_full_r);
                accum_fir_segs_fp16::<B>(
                    &mut early_l,
                    &mut early_r,
                    &slab.pro_delta.fir_weights_l_pro,
                    &slab.pro_delta.fir_weights_r_pro,
                    slab.pro_delta.fir_hist_l_pro.as_chunks::<16>().0,
                    slab.pro_delta.fir_hist_r_pro.as_chunks::<16>().0,
                );
                if tier == Tier::Ultra {
                    shift_hist_and_carry(&mut slab.ultra_delta.fir_hist_l_ultra, c_pro_l);
                    shift_hist_and_carry(&mut slab.ultra_delta.fir_hist_r_ultra, c_pro_r);
                    accum_fir_segs_fp16::<B>(
                        &mut early_l,
                        &mut early_r,
                        &slab.ultra_delta.fir_weights_l_ultra,
                        &slab.ultra_delta.fir_weights_r_ultra,
                        slab.ultra_delta.fir_hist_l_ultra.as_chunks::<16>().0,
                        slab.ultra_delta.fir_hist_r_ultra.as_chunks::<16>().0,
                    );
                }
            }
        }
        (early_l, early_r)
    };

    let active_banks = slab.cold().active_kautz_blocks.min(MAX_KAUTZ_BANKS);
    let mut onset_u_l = [[0.0_f32; 4]; MAX_KAUTZ_BANKS];
    let mut onset_u_r = [[0.0_f32; 4]; MAX_KAUTZ_BANKS];
    let er_lite = slab.lite.er_sparse_lite;
    let er_full = if tier >= Tier::Full {
        Some(slab.full_delta.er_sparse_full)
    } else {
        None
    };
    let er_lr = {
        let cold = slab.cold_mut();
        let wp = cold.conv_ring_pos & ER_SPARSE_RING_MASK;
        cold.conv_ring_l[wp] = flush_recursive_state_f32(pre_l);
        cold.conv_ring_r[wp] = flush_recursive_state_f32(pre_r);
        cold.conv_ring_pos = (wp + 1) & ER_SPARSE_RING_MASK;
        step_er_sparse_and_kautz_onsets(
            ErSparseRingView {
                ring_l: &cold.conv_ring_l,
                ring_r: &cold.conv_ring_r,
                write_pos: wp,
            },
            &er_lite,
            er_full.as_ref(),
            &cold.kautz_slew.onset_delay_samp[..active_banks],
            &cold.kautz_slew.c_cross[..active_banks],
            &mut onset_u_l[..active_banks],
            &mut onset_u_r[..active_banks],
        )
    };

    let (mut sum_l, mut sum_r) = (0.0_f32, 0.0_f32);
    for b in 0..active_banks {
        let (yl, yr) = slab
            .kautz_bank_mut(b)
            .step_stereo_lanes::<B>(onset_u_l[b], onset_u_r[b]);
        sum_l += yl;
        sum_r += yr;
    }
    (early.0 + er_lr.0 + sum_l, early.1 + er_lr.1 + sum_r)
}

#[cold]
#[inline(never)]
fn step_early_fir_ext_chunk4<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    pre_lr: [[f32; 2]; 4],
) -> [[f32; 2]; 4] {
    let mut early_lr = [[0.0_f32; 2]; 4];
    let ext = &mut slab.cold_mut().convolver_fir_ext;
    for (f, &[pl, pr]) in pre_lr.iter().enumerate() {
        let ((el, er), _) = ext.step_frame(pl, pr);
        early_lr[f] = [el, er];
    }
    early_lr
}

#[inline(never)]
fn step_early_fir_upper_chunk4<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    tier: Tier,
    pre_lr: [[f32; 2]; 4],
) -> [[f32; 2]; 4] {
    let mut work_l = [0.0_f32; CONVOLVER_WORK_LEN];
    let mut work_r = [0.0_f32; CONVOLVER_WORK_LEN];

    for f in 0..4 {
        work_l[3 - f] = flush_recursive_state_f32(pre_lr[f][0]);
        work_r[3 - f] = flush_recursive_state_f32(pre_lr[f][1]);
    }
    work_l[4..36].copy_from_slice(&slab.lite.fir_hist_l);
    work_r[4..36].copy_from_slice(&slab.lite.fir_hist_r);
    if tier >= Tier::Full {
        work_l[36..52].copy_from_slice(&slab.full_delta.fir_hist_l_full);
        work_r[36..52].copy_from_slice(&slab.full_delta.fir_hist_r_full);
    }
    if tier >= Tier::Pro {
        work_l[52..100].copy_from_slice(&slab.pro_delta.fir_hist_l_pro);
        work_r[52..100].copy_from_slice(&slab.pro_delta.fir_hist_r_pro);
    }
    if tier == Tier::Ultra {
        work_l[100..132].copy_from_slice(&slab.ultra_delta.fir_hist_l_ultra);
        work_r[100..132].copy_from_slice(&slab.ultra_delta.fir_hist_r_ultra);
    }

    let mut early_lr = [[0.0_f32; 2]; 4];
    {
        let cache = &slab.cold().core_cache;
        let wl = &cache.fir_wl;
        let wr = &cache.fir_wr;
        for (f, early_slot) in early_lr.iter_mut().enumerate() {
            let start = 3 - f;
            let mut early_l = 0.0_f32;
            let mut early_r = 0.0_f32;
            accum_fir_work_segs::<B>(
                &mut early_l,
                &mut early_r,
                &wl[0..2],
                &wr[0..2],
                &work_l[start..],
                &work_r[start..],
            );
            if tier >= Tier::Full {
                accum_fir_work_segs::<B>(
                    &mut early_l,
                    &mut early_r,
                    &wl[2..3],
                    &wr[2..3],
                    &work_l[start + 32..],
                    &work_r[start + 32..],
                );
                if tier >= Tier::Pro {
                    accum_fir_work_segs::<B>(
                        &mut early_l,
                        &mut early_r,
                        &wl[3..6],
                        &wr[3..6],
                        &work_l[start + 48..],
                        &work_r[start + 48..],
                    );
                    if tier == Tier::Ultra {
                        accum_fir_work_segs::<B>(
                            &mut early_l,
                            &mut early_r,
                            &wl[6..8],
                            &wr[6..8],
                            &work_l[start + 96..],
                            &work_r[start + 96..],
                        );
                    }
                }
            }
            *early_slot = [early_l, early_r];
        }
    }

    slab.lite.fir_hist_l.copy_from_slice(&work_l[0..32]);
    slab.lite.fir_hist_r.copy_from_slice(&work_r[0..32]);
    if tier >= Tier::Full {
        slab.full_delta
            .fir_hist_l_full
            .copy_from_slice(&work_l[32..48]);
        slab.full_delta
            .fir_hist_r_full
            .copy_from_slice(&work_r[32..48]);
    }
    if tier >= Tier::Pro {
        slab.pro_delta
            .fir_hist_l_pro
            .copy_from_slice(&work_l[48..96]);
        slab.pro_delta
            .fir_hist_r_pro
            .copy_from_slice(&work_r[48..96]);
    }
    if tier == Tier::Ultra {
        slab.ultra_delta
            .fir_hist_l_ultra
            .copy_from_slice(&work_l[96..128]);
        slab.ultra_delta
            .fir_hist_r_ultra
            .copy_from_slice(&work_r[96..128]);
    }
    early_lr
}

#[inline(always)]
fn eval_er_taps_slice(
    taps: &[ErTapDecoded],
    conv_ring_l: &[f32; ER_SPARSE_RING_CAP],
    conv_ring_r: &[f32; ER_SPARSE_RING_CAP],
    wp: usize,
) -> (f32, f32) {
    let (mut acc_l, mut acc_r) = (0.0_f32, 0.0_f32);
    for tap in taps {
        let p0 = wp.wrapping_sub(tap.idx_int) & ER_SPARSE_RING_MASK;
        let p1 = p0.wrapping_sub(1) & ER_SPARSE_RING_MASK;
        let x_l = conv_ring_l[p0] + tap.frac * (conv_ring_l[p1] - conv_ring_l[p0]);
        let x_r = conv_ring_r[p0] + tap.frac * (conv_ring_r[p1] - conv_ring_r[p0]);
        acc_l += tap.g_ll * x_l + tap.g_lr * x_r;
        acc_r += tap.g_rl * x_l + tap.g_rr * x_r;
    }
    (
        canonicalize_zero_f32_bits(acc_l),
        canonicalize_zero_f32_bits(acc_r),
    )
}

/// Steps 4 frames of `ModalConvolver v4` Early FIR (shifting hot `48 kHz` FIR histories once by `4`
/// against pre-decoded cached weight tiles), `ErSparseBank`, and per-pair `KautzStereoBank4`s with
/// `0-ULP` parity against 4× [`step_convolver_frame`].
#[cfg_attr(feature = "profile-stages", inline(never))]
#[cfg_attr(not(feature = "profile-stages"), inline(always))]
pub(super) fn step_convolver_chunk4<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    pre_lr: [[f32; 2]; 4],
) -> [[f32; 2]; 4] {
    if !slab.cold().core_cache.valid_static {
        refresh_core_static_cache(slab);
    }
    let tier = slab.lite.tier;
    let early_lr = if slab.cold_fir_ext() {
        step_early_fir_ext_chunk4(slab, pre_lr)
    } else if tier == Tier::Lite {
        let mut work_l = [0.0_f32; CONVOLVER_LITE_WORK_LEN];
        let mut work_r = [0.0_f32; CONVOLVER_LITE_WORK_LEN];
        for f in 0..4 {
            work_l[3 - f] = flush_recursive_state_f32(pre_lr[f][0]);
            work_r[3 - f] = flush_recursive_state_f32(pre_lr[f][1]);
        }
        work_l[4..36].copy_from_slice(&slab.lite.fir_hist_l);
        work_r[4..36].copy_from_slice(&slab.lite.fir_hist_r);
        let mut early = [[0.0_f32; 2]; 4];
        {
            let cache = &slab.cold().core_cache;
            let wl_lite = &cache.fir_wl[..2];
            let wr_lite = &cache.fir_wr[..2];
            for (f, early_slot) in early.iter_mut().enumerate() {
                let start = 3 - f;
                let mut early_l = 0.0_f32;
                let mut early_r = 0.0_f32;
                accum_fir_work_segs::<B>(
                    &mut early_l,
                    &mut early_r,
                    wl_lite,
                    wr_lite,
                    &work_l[start..],
                    &work_r[start..],
                );
                *early_slot = [early_l, early_r];
            }
        }
        slab.lite.fir_hist_l.copy_from_slice(&work_l[0..32]);
        slab.lite.fir_hist_r.copy_from_slice(&work_r[0..32]);
        early
    } else {
        step_early_fir_upper_chunk4(slab, tier, pre_lr)
    };

    let active_banks = slab.cold().active_kautz_blocks.min(MAX_KAUTZ_BANKS);
    let mut er_lr = [(0.0_f32, 0.0_f32); 4];
    let wp_start = {
        let cold = slab.cold_mut();
        let wp0 = cold.conv_ring_pos & ER_SPARSE_RING_MASK;
        let er_lite_count = cold.core_cache.er_lite_count.min(16);
        let er_count = cold.core_cache.er_count.min(16).max(er_lite_count);
        let er_taps_lite = &cold.core_cache.er_taps[..er_lite_count];
        let er_taps_full = &cold.core_cache.er_taps[er_lite_count..er_count];
        let conv_ring_l = &mut cold.conv_ring_l;
        let conv_ring_r = &mut cold.conv_ring_r;
        for (f, &[pl, pr]) in pre_lr.iter().enumerate() {
            let wp = (wp0 + f) & ER_SPARSE_RING_MASK;
            conv_ring_l[wp] = flush_recursive_state_f32(pl);
            conv_ring_r[wp] = flush_recursive_state_f32(pr);
            if er_count > 0 {
                let (mut er_l, mut er_r) =
                    eval_er_taps_slice(er_taps_lite, conv_ring_l, conv_ring_r, wp);
                if !er_taps_full.is_empty() {
                    let (fl, fr) = eval_er_taps_slice(er_taps_full, conv_ring_l, conv_ring_r, wp);
                    er_l += fl;
                    er_r += fr;
                }
                er_lr[f] = (er_l, er_r);
            }
        }
        cold.conv_ring_pos = (wp0 + 4) & ER_SPARSE_RING_MASK;
        wp0
    };

    let mut kautz_sum = [[0.0_f32; 2]; 4];
    for b in 0..active_banks {
        let mut u_l4 = [[0.0_f32; 4]; 4];
        let mut u_r4 = [[0.0_f32; 4]; 4];
        {
            let cold = slab.cold();
            let delays = cold.kautz_slew.onset_delay_samp[b];
            let cc = cold.kautz_slew.c_cross[b];
            for f in 0..4 {
                let wp = (wp_start + f) & ER_SPARSE_RING_MASK;
                for p in 0..4 {
                    let d = usize::from(delays[p]) & ER_SPARSE_RING_MASK;
                    let idx = wp.wrapping_sub(d) & ER_SPARSE_RING_MASK;
                    let xl = cold.conv_ring_l[idx];
                    let xr = cold.conv_ring_r[idx];
                    u_l4[f][p] = xl + cc[p] * xr;
                    u_r4[f][p] = xr + cc[p] * xl;
                }
            }
        }
        let bank = slab.kautz_bank_mut(b);
        let mut ks = bank.to_kernel_state::<B>();
        for f in 0..4 {
            let (yl, yr) = step_kautz_quad_lanes_stereo8::<B>(&mut ks, u_l4[f], u_r4[f]);
            kautz_sum[f][0] += yl;
            kautz_sum[f][1] += yr;
        }
        bank.store_kernel_state::<B>(&ks);
    }

    let mut out = [[0.0_f32; 2]; 4];
    for f in 0..4 {
        out[f] = [
            early_lr[f][0] + er_lr[f].0 + kautz_sum[f][0],
            early_lr[f][1] + er_lr[f].1 + kautz_sum[f][1],
        ];
    }
    out
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use crate::bin::{
        Arena1FullDeltaWire, Arena2ProDeltaWire, Arena3UltraDeltaWire, DNBN_FLAG_STEREO_OUT,
        DnamBinBuildInput, DnamBinView, encode_dnam_bin_into,
    };
    use crate::graph::slab::hydrate::hydrate_slab_owned;
    use crate::math::{DefaultMathBackend, ScalarBackend};
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::F32;

    fn verify_convolver_chunk4_parity<B: GraphBackend>(tier: Tier, host_hz: f32) {
        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        a0.crossbar.cell_desc.tier_flags = zerocopy::byteorder::little_endian::U16::new(0x000F);
        for i in 0..32 {
            a0.conv_fir_lite.fir_l[i] = F32::new(((i as f32) + 1.0) * 0.004);
            a0.conv_fir_lite.fir_r[i] = F32::new(-((i as f32) + 2.0) * 0.003);
        }
        for b in 0..2 {
            for p in 0..4 {
                a0.conv_kautz_lite[b].r_low[p] = F32::new(0.80 - 0.05 * (p as f32));
                a0.conv_kautz_lite[b].onset_delay_samp[p] =
                    zerocopy::byteorder::little_endian::U16::new((p as u16) * 2);
                a0.conv_kautz_lite[b].c_cross_fp16[p] =
                    zerocopy::byteorder::little_endian::U16::new(crate::math::f32_to_fp16(0.05));
                a0.conv_kautz_lite[b].theta[p] = F32::new(0.15 + 0.1 * (p as f32));
                a0.conv_kautz_lite[b].b_gamma[p] = F32::new(0.25);
                a0.conv_kautz_lite[b].c_re_l[p] = F32::new(0.4);
                a0.conv_kautz_lite[b].c_im_l[p] = F32::new(-0.15);
                a0.conv_kautz_lite[b].c_re_r[p] = F32::new(-0.3);
                a0.conv_kautz_lite[b].c_im_r[p] = F32::new(0.2);
            }
        }
        let mut a1 = Arena1FullDeltaWire::new_zeroed();
        for i in 0..16 {
            a1.conv_fir_full.fir_l[i] = F32::new(0.002 * ((i as f32) + 1.0));
            a1.conv_fir_full.fir_r[i] = F32::new(-0.0015 * ((i as f32) + 1.0));
        }
        let mut a2 = Arena2ProDeltaWire::new_zeroed();
        for i in 0..48 {
            a2.conv_fir_pro.fir_l[i] = F32::new(-0.001 * ((i as f32) + 1.0));
            a2.conv_fir_pro.fir_r[i] = F32::new(0.0012 * ((i as f32) + 1.0));
        }
        let mut a3 = Arena3UltraDeltaWire::new_zeroed();
        for i in 0..32 {
            a3.conv_fir_ultra.fir_l[i] = F32::new(0.0008 * ((i as f32) + 1.0));
            a3.conv_fir_ultra.fir_r[i] = F32::new(-0.0009 * ((i as f32) + 1.0));
        }
        let input = DnamBinBuildInput {
            reference_sample_rate_hz: 48_000,
            header_flags: DNBN_FLAG_STEREO_OUT,
            ext_ring_pow2_frames: 0,
            ext_ring_lines: 0,
            ext_ring_format: 0,
            declared_max_delay_48k: 128,
            dc_blocker_pole_5hz: crate::math::TANK_DC_BLOCKER_48K_F32,
            tail_time_ms: 100.0,
            ro_pole_48k: 0.99,
            switch_xfade_samples: 0,
            content_hash_prefix: [0; 8],
            controls: &[],
            cp1_overflow: &[],
            tsyn: &[],
            cext: None,
            arena0: &a0,
            arena1: Some(&a1),
            arena2: Some(&a2),
            arena3: Some(&a3),
        };
        let mut bin_buf = alloc::vec![0_u8; 32_768];
        let bin_len = encode_dnam_bin_into(&input, &mut bin_buf).unwrap();
        let view = DnamBinView::parse(&bin_buf[..bin_len]).unwrap();

        let mut slab_a = hydrate_slab_owned::<B>(&view, tier, host_hz, false).unwrap();
        let mut slab_b = hydrate_slab_owned::<B>(&view, tier, host_hz, false).unwrap();

        // Run 6 consecutive 4-frame chunks (>16 onset delay + full Ultra 128-tap depth).
        for chunk in 0..6 {
            let mut pre_lr = [[0.0_f32; 2]; 4];
            for f in 0..4 {
                let n = (chunk * 4 + f) as f32;
                pre_lr[f] = [0.35 * (n * 0.17 - 0.9), -0.25 * (n * 0.23 - 1.1)];
            }
            let chunk_out = step_convolver_chunk4(&mut slab_a, pre_lr);
            for (f, &[pl, pr]) in pre_lr.iter().enumerate() {
                let (fl, fr) = step_convolver_frame(&mut slab_b, pl, pr);
                assert_eq!(chunk_out[f][0].to_bits(), fl.to_bits());
                assert_eq!(chunk_out[f][1].to_bits(), fr.to_bits());
            }
        }
        assert_eq!(
            slab_a.lite.fir_hist_l.map(f32::to_bits),
            slab_b.lite.fir_hist_l.map(f32::to_bits)
        );
        assert_eq!(
            slab_a.ultra_delta.fir_hist_r_ultra.map(f32::to_bits),
            slab_b.ultra_delta.fir_hist_r_ultra.map(f32::to_bits)
        );
    }

    #[test]
    fn test_step_convolver_chunk4_zero_ulp_parity_all_tiers_and_high_sr() {
        for &tier in &[Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra] {
            verify_convolver_chunk4_parity::<ScalarBackend>(tier, 48_000.0);
            verify_convolver_chunk4_parity::<DefaultMathBackend>(tier, 48_000.0);
        }
        verify_convolver_chunk4_parity::<DefaultMathBackend>(Tier::Pro, 96_000.0);
    }

    fn verify_er_sparse_two_bank_chunk4_parity<B: GraphBackend>(
        tier: Tier,
        host_hz: f32,
        enable_lite: bool,
        enable_full: bool,
        cancel_signed_zero: bool,
    ) {
        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        a0.crossbar.cell_desc.tier_flags = zerocopy::byteorder::little_endian::U16::new(0x000F);
        let mut a1 = Arena1FullDeltaWire::new_zeroed();
        let a2 = Arena2ProDeltaWire::new_zeroed();
        let a3 = Arena3UltraDeltaWire::new_zeroed();

        for i in 0..8 {
            let d_lite = (i as u16) * 3 + 1;
            let d_full = (i as u16) * 3 + 2;
            if enable_lite {
                let g = if cancel_signed_zero {
                    0.25_f32
                } else {
                    0.15 + 0.03 * (i as f32)
                };
                let g_x = if cancel_signed_zero {
                    0.125_f32
                } else {
                    -0.08 + 0.02 * (i as f32)
                };
                a0.conv_er_lite.tap_delay_48k[i] =
                    zerocopy::byteorder::little_endian::U16::new(d_lite);
                a0.conv_er_lite.tap_gain_ll_fp16[i] =
                    zerocopy::byteorder::little_endian::U16::new(crate::math::f32_to_fp16(g));
                a0.conv_er_lite.tap_gain_lr_fp16[i] =
                    zerocopy::byteorder::little_endian::U16::new(crate::math::f32_to_fp16(g_x));
                a0.conv_er_lite.tap_gain_rl_fp16[i] =
                    zerocopy::byteorder::little_endian::U16::new(crate::math::f32_to_fp16(-g_x));
                a0.conv_er_lite.tap_gain_rr_fp16[i] =
                    zerocopy::byteorder::little_endian::U16::new(crate::math::f32_to_fp16(g * 0.8));
            }
            if enable_full {
                let g = if cancel_signed_zero {
                    -0.25_f32
                } else {
                    0.11 + 0.025 * (i as f32)
                };
                let g_x = if cancel_signed_zero {
                    -0.125_f32
                } else {
                    0.07 - 0.015 * (i as f32)
                };
                a1.conv_er_full.tap_delay_48k[i] =
                    zerocopy::byteorder::little_endian::U16::new(if cancel_signed_zero {
                        d_lite
                    } else {
                        d_full
                    });
                a1.conv_er_full.tap_gain_ll_fp16[i] =
                    zerocopy::byteorder::little_endian::U16::new(crate::math::f32_to_fp16(g));
                a1.conv_er_full.tap_gain_lr_fp16[i] =
                    zerocopy::byteorder::little_endian::U16::new(crate::math::f32_to_fp16(g_x));
                a1.conv_er_full.tap_gain_rl_fp16[i] =
                    zerocopy::byteorder::little_endian::U16::new(crate::math::f32_to_fp16(-g_x));
                a1.conv_er_full.tap_gain_rr_fp16[i] =
                    zerocopy::byteorder::little_endian::U16::new(crate::math::f32_to_fp16(g * 0.8));
            }
        }

        let input = DnamBinBuildInput {
            reference_sample_rate_hz: 48_000,
            header_flags: DNBN_FLAG_STEREO_OUT,
            ext_ring_pow2_frames: 0,
            ext_ring_lines: 0,
            ext_ring_format: 0,
            declared_max_delay_48k: 128,
            dc_blocker_pole_5hz: crate::math::TANK_DC_BLOCKER_48K_F32,
            tail_time_ms: 0.0,
            ro_pole_48k: 0.99,
            switch_xfade_samples: 0,
            content_hash_prefix: [0; 8],
            controls: &[],
            cp1_overflow: &[],
            tsyn: &[],
            cext: None,
            arena0: &a0,
            arena1: Some(&a1),
            arena2: Some(&a2),
            arena3: Some(&a3),
        };
        let mut bin_buf = alloc::vec![0_u8; 32_768];
        let bin_len = encode_dnam_bin_into(&input, &mut bin_buf).unwrap();
        let view = DnamBinView::parse(&bin_buf[..bin_len]).unwrap();

        let mut slab_a = hydrate_slab_owned::<B>(&view, tier, host_hz, false).unwrap();
        let mut slab_b = hydrate_slab_owned::<B>(&view, tier, host_hz, false).unwrap();
        let expected_lite = if enable_lite { 8 } else { 0 };
        let expected_total = expected_lite
            + if enable_full && tier >= Tier::Full {
                8
            } else {
                0
            };
        assert_eq!(slab_a.cold().core_cache.er_lite_count, expected_lite);
        assert_eq!(slab_a.cold().core_cache.er_count, expected_total);

        for chunk in 0..16 {
            let mut pre_lr = [[0.0_f32; 2]; 4];
            for f in 0..4 {
                if cancel_signed_zero && chunk >= 12 {
                    pre_lr[f] = [-0.0_f32, -0.0_f32];
                } else if cancel_signed_zero {
                    pre_lr[f] = [0.25, -0.25];
                } else {
                    let n = (chunk * 4 + f) as f32;
                    pre_lr[f] = [
                        0.45 * (n * 0.19 - 0.5).sin(),
                        -0.38 * (n * 0.27 + 0.3).cos(),
                    ];
                }
            }
            let chunk_out = step_convolver_chunk4(&mut slab_a, pre_lr);
            for (f, &[pl, pr]) in pre_lr.iter().enumerate() {
                let (fl, fr) = step_convolver_frame(&mut slab_b, pl, pr);
                assert_eq!(chunk_out[f][0].to_bits(), fl.to_bits());
                assert_eq!(chunk_out[f][1].to_bits(), fr.to_bits());
                if cancel_signed_zero {
                    assert_eq!(chunk_out[f][0].to_bits(), 0);
                    assert_eq!(chunk_out[f][1].to_bits(), 0);
                }
            }
        }
    }

    #[test]
    fn test_step_convolver_chunk4_er_sparse_two_bank_zero_ulp_parity() {
        for &tier in &[Tier::Full, Tier::Pro, Tier::Ultra] {
            for &fs in &[44_100.0_f32, 48_000.0, 96_000.0, 192_000.0] {
                verify_er_sparse_two_bank_chunk4_parity::<DefaultMathBackend>(
                    tier, fs, true, true, false,
                );
                verify_er_sparse_two_bank_chunk4_parity::<ScalarBackend>(
                    tier, fs, true, true, false,
                );
            }
        }
        verify_er_sparse_two_bank_chunk4_parity::<DefaultMathBackend>(
            Tier::Full,
            48_000.0,
            false,
            true,
            false,
        );
        verify_er_sparse_two_bank_chunk4_parity::<DefaultMathBackend>(
            Tier::Full,
            48_000.0,
            true,
            false,
            false,
        );
        verify_er_sparse_two_bank_chunk4_parity::<DefaultMathBackend>(
            Tier::Full,
            48_000.0,
            true,
            true,
            true,
        );
    }
}
