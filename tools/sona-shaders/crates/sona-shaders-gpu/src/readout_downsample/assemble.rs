#![forbid(unsafe_code)]

//! `dir_mode == 0` (`READOUT_DIR_ASSEMBLE_PHI`) orthogonal `28`-feature strip basis (`8` binomial
//! `L_2` + `8` `L_4` + `12` `L_5`) + `G_di` dry column assembly for `readout_downsample_256`
//! inside `2,560 B` SRAM (`ADR-0030`, `ref[train.pipeline.webgpu-scans-and-ozaki]`).

use crate::abi::{
    GPU_FEATURES_PER_STRIP, READOUT_DOWNSAMPLE_BUF_FLOATS, READOUT_DOWNSAMPLE_HALO_FRAMES,
    READOUT_FILTER_BYPASS_1X, READOUT_FILTER_HB23_4X_TO_2X, READOUT_FLAG_INCLUDE_DRY_G_DI,
    READOUT_FLAG_MONO_4LANE, ReadoutDownsampleUniforms, TILE_FRAMES,
};
use crate::reduce::wg_barrier;
use crate::strip_math::{flush_zero, get_lane, load_vec4, store_f32};
use spirv_std::glam::{UVec3, Vec4};

use super::eval_hb_decimate;

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn load_l2_feature_at(
    ss_idx: usize,
    m_core: usize,
    lag: usize,
    num_core_frames: usize,
    ortho_taps_stride: usize,
    tap_group: usize,
    lane: usize,
    is_mono: bool,
    l2_taps: &[Vec4],
) -> (f32, f32) {
    if m_core >= lag {
        let f_base = (ss_idx * num_core_frames + (m_core - lag)) * ortho_taps_stride;
        let vl = get_lane(load_vec4(l2_taps, f_base + tap_group), lane);
        let vr = if is_mono {
            0.0
        } else {
            get_lane(load_vec4(l2_taps, f_base + 2 + tap_group), lane)
        };
        (flush_zero(vl), flush_zero(vr))
    } else {
        (0.0, 0.0)
    }
}

/// Loads one scalar `(L, R)` orthogonal feature sample `feat_k in 0..28` for `(ss_idx, m_core)`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn load_strip_feature_lr(
    ss_idx: usize,
    m_core: usize,
    num_core_frames: usize,
    feat_k: usize,
    is_master4x: bool,
    is_mono: bool,
    l2_taps: &[Vec4],
    l4_taps: &[Vec4],
    l5_taps: &[Vec4],
) -> (f32, f32) {
    if m_core >= num_core_frames {
        return (0.0, 0.0);
    }
    let ortho_taps_stride = if is_mono { 2_usize } else { 4_usize };
    let l5_taps_stride = if is_mono { 3_usize } else { 6_usize };

    if feat_k < 8 {
        let tap_group = feat_k >> 2;
        let lane = feat_k & 3;
        if is_master4x {
            let (l0, r0) = load_l2_feature_at(
                ss_idx,
                m_core,
                0,
                num_core_frames,
                ortho_taps_stride,
                tap_group,
                lane,
                is_mono,
                l2_taps,
            );
            let (l1, r1) = load_l2_feature_at(
                ss_idx,
                m_core,
                1,
                num_core_frames,
                ortho_taps_stride,
                tap_group,
                lane,
                is_mono,
                l2_taps,
            );
            let (l2, r2) = load_l2_feature_at(
                ss_idx,
                m_core,
                2,
                num_core_frames,
                ortho_taps_stride,
                tap_group,
                lane,
                is_mono,
                l2_taps,
            );
            let (l3, r3) = load_l2_feature_at(
                ss_idx,
                m_core,
                3,
                num_core_frames,
                ortho_taps_stride,
                tap_group,
                lane,
                is_mono,
                l2_taps,
            );
            let (l4, r4) = load_l2_feature_at(
                ss_idx,
                m_core,
                4,
                num_core_frames,
                ortho_taps_stride,
                tap_group,
                lane,
                is_mono,
                l2_taps,
            );
            (
                flush_zero(0.0625 * ((l0 + l4) + 4.0 * (l1 + l3) + 6.0 * l2)),
                flush_zero(0.0625 * ((r0 + r4) + 4.0 * (r1 + r3) + 6.0 * r2)),
            )
        } else {
            let (l0, r0) = load_l2_feature_at(
                ss_idx,
                m_core,
                0,
                num_core_frames,
                ortho_taps_stride,
                tap_group,
                lane,
                is_mono,
                l2_taps,
            );
            let (l1, r1) = load_l2_feature_at(
                ss_idx,
                m_core,
                1,
                num_core_frames,
                ortho_taps_stride,
                tap_group,
                lane,
                is_mono,
                l2_taps,
            );
            let (l2, r2) = load_l2_feature_at(
                ss_idx,
                m_core,
                2,
                num_core_frames,
                ortho_taps_stride,
                tap_group,
                lane,
                is_mono,
                l2_taps,
            );
            (
                flush_zero(0.25 * ((l0 + l2) + 2.0 * l1)),
                flush_zero(0.25 * ((r0 + r2) + 2.0 * r1)),
            )
        }
    } else if feat_k < 16 {
        let local_k = feat_k - 8;
        let tap_group = local_k >> 2;
        let lane = local_k & 3;
        let f_base = (ss_idx * num_core_frames + m_core) * ortho_taps_stride;
        let vl = get_lane(load_vec4(l4_taps, f_base + tap_group), lane);
        let vr = if is_mono {
            0.0
        } else {
            get_lane(load_vec4(l4_taps, f_base + 2 + tap_group), lane)
        };
        (flush_zero(vl), flush_zero(vr))
    } else {
        let local_k = feat_k - 16;
        let tap_group = local_k >> 2;
        let lane = local_k & 3;
        let f_base = (ss_idx * num_core_frames + m_core) * l5_taps_stride;
        let vl = get_lane(load_vec4(l5_taps, f_base + tap_group), lane);
        let vr = if is_mono {
            0.0
        } else {
            get_lane(load_vec4(l5_taps, f_base + 3 + tap_group), lane)
        };
        (flush_zero(vl), flush_zero(vr))
    }
}

/// Assembles column-major `Phi` (`D in {30, 58, 114, 226}`) into `primary_out`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn run_assemble_phi(
    wg_id: UVec3,
    lid: usize,
    uniforms: &ReadoutDownsampleUniforms,
    l2_taps: &[Vec4],
    l4_taps: &[Vec4],
    l5_taps: &[Vec4],
    dry_audio: &[Vec4],
    primary_out: &mut [f32],
    buf_l: &mut [f32; READOUT_DOWNSAMPLE_BUF_FLOATS],
    buf_r: &mut [f32; READOUT_DOWNSAMPLE_BUF_FLOATS],
) {
    let num_core = uniforms.num_core_frames as usize;
    let num_out = uniforms.num_out_frames as usize;
    let num_strips = uniforms.num_strips as usize;
    let num_stems = uniforms.num_stems as usize;
    let feat_dim = uniforms.feature_dim as usize;
    let is_mono = (uniforms.mode_flags & READOUT_FLAG_MONO_4LANE) != 0;
    let include_dry = (uniforms.mode_flags & READOUT_FLAG_INCLUDE_DRY_G_DI) != 0;
    let filter = uniforms.filter_mode;
    let mode_flags = uniforms.mode_flags;
    let is_master4x = filter == READOUT_FILTER_HB23_4X_TO_2X;
    let is_decim = filter != READOUT_FILTER_BYPASS_1X;

    let tile_idx = wg_id.x as usize;
    let strip_idx = wg_id.y as usize;
    let stem_idx = wg_id.z as usize;
    if stem_idx >= num_stems {
        return;
    }
    let tile_frame0 = tile_idx * TILE_FRAMES;
    if tile_frame0 >= num_core {
        return;
    }

    let ch_planes = if is_mono { 1_usize } else { 2_usize };
    let stem_phi_base = stem_idx * ch_planes * feat_dim * num_out;

    if strip_idx < num_strips {
        let ss_idx = stem_idx * num_strips + strip_idx;
        let mut feat_k = 0_usize;
        while feat_k < GPU_FEATURES_PER_STRIP {
            let (vl, vr) = load_strip_feature_lr(
                ss_idx,
                tile_frame0 + lid,
                num_core,
                feat_k,
                is_master4x,
                is_mono,
                l2_taps,
                l4_taps,
                l5_taps,
            );
            buf_l[READOUT_DOWNSAMPLE_HALO_FRAMES + lid] = vl;
            if !is_mono {
                buf_r[READOUT_DOWNSAMPLE_HALO_FRAMES + lid] = vr;
            }
            if is_decim && lid < READOUT_DOWNSAMPLE_HALO_FRAMES {
                let (hl, hr) = if tile_frame0 + lid >= READOUT_DOWNSAMPLE_HALO_FRAMES {
                    load_strip_feature_lr(
                        ss_idx,
                        tile_frame0 + lid - READOUT_DOWNSAMPLE_HALO_FRAMES,
                        num_core,
                        feat_k,
                        is_master4x,
                        is_mono,
                        l2_taps,
                        l4_taps,
                        l5_taps,
                    )
                } else {
                    (0.0, 0.0)
                };
                buf_l[lid] = hl;
                if !is_mono {
                    buf_r[lid] = hr;
                }
            }
            wg_barrier();

            let col = strip_idx * GPU_FEATURES_PER_STRIP + feat_k;
            if is_decim {
                if lid < (TILE_FRAMES >> 1) {
                    let out_f = (tile_frame0 >> 1) + lid;
                    if out_f < num_out {
                        let m0_buf = READOUT_DOWNSAMPLE_HALO_FRAMES + (lid << 1);
                        let yl = eval_hb_decimate(buf_l, m0_buf, filter, mode_flags);
                        store_f32(primary_out, stem_phi_base + col * num_out + out_f, yl);
                        if !is_mono {
                            let yr = eval_hb_decimate(buf_r, m0_buf, filter, mode_flags);
                            store_f32(
                                primary_out,
                                stem_phi_base + (feat_dim + col) * num_out + out_f,
                                yr,
                            );
                        }
                    }
                }
            } else {
                let out_f = tile_frame0 + lid;
                if out_f < num_out {
                    store_f32(
                        primary_out,
                        stem_phi_base + col * num_out + out_f,
                        buf_l[READOUT_DOWNSAMPLE_HALO_FRAMES + lid],
                    );
                    if !is_mono {
                        store_f32(
                            primary_out,
                            stem_phi_base + (feat_dim + col) * num_out + out_f,
                            buf_r[READOUT_DOWNSAMPLE_HALO_FRAMES + lid],
                        );
                    }
                }
            }
            wg_barrier();
            feat_k += 1;
        }
    } else if include_dry && strip_idx == num_strips {
        let col_base = num_strips * GPU_FEATURES_PER_STRIP;
        let m_cur = tile_frame0 + lid;
        let dry_cur = if m_cur < num_core {
            load_vec4(dry_audio, stem_idx * num_core + m_cur)
        } else {
            Vec4::ZERO
        };
        buf_l[READOUT_DOWNSAMPLE_HALO_FRAMES + lid] = flush_zero(dry_cur.x);
        buf_r[READOUT_DOWNSAMPLE_HALO_FRAMES + lid] =
            if is_mono { 0.0 } else { flush_zero(dry_cur.y) };
        if is_decim && lid < READOUT_DOWNSAMPLE_HALO_FRAMES {
            let dry_h = if tile_frame0 + lid >= READOUT_DOWNSAMPLE_HALO_FRAMES {
                let mh = tile_frame0 + lid - READOUT_DOWNSAMPLE_HALO_FRAMES;
                if mh < num_core {
                    load_vec4(dry_audio, stem_idx * num_core + mh)
                } else {
                    Vec4::ZERO
                }
            } else {
                Vec4::ZERO
            };
            buf_l[lid] = flush_zero(dry_h.x);
            buf_r[lid] = if is_mono { 0.0 } else { flush_zero(dry_h.y) };
        }
        wg_barrier();

        if is_decim {
            if lid < (TILE_FRAMES >> 1) {
                let out_f = (tile_frame0 >> 1) + lid;
                if out_f < num_out {
                    let m0_buf = READOUT_DOWNSAMPLE_HALO_FRAMES + (lid << 1);
                    let dl = eval_hb_decimate(buf_l, m0_buf, filter, mode_flags);
                    let dr = if is_mono {
                        0.0
                    } else {
                        eval_hb_decimate(buf_r, m0_buf, filter, mode_flags)
                    };
                    store_f32(primary_out, stem_phi_base + col_base * num_out + out_f, dl);
                    if !is_mono {
                        store_f32(
                            primary_out,
                            stem_phi_base + (col_base + 1) * num_out + out_f,
                            dr,
                        );
                        store_f32(
                            primary_out,
                            stem_phi_base + (feat_dim + col_base) * num_out + out_f,
                            dl,
                        );
                        store_f32(
                            primary_out,
                            stem_phi_base + (feat_dim + col_base + 1) * num_out + out_f,
                            dr,
                        );
                    }
                }
            }
        } else {
            let out_f = tile_frame0 + lid;
            if out_f < num_out {
                let dl = buf_l[READOUT_DOWNSAMPLE_HALO_FRAMES + lid];
                let dr = buf_r[READOUT_DOWNSAMPLE_HALO_FRAMES + lid];
                store_f32(primary_out, stem_phi_base + col_base * num_out + out_f, dl);
                if !is_mono {
                    store_f32(
                        primary_out,
                        stem_phi_base + (col_base + 1) * num_out + out_f,
                        dr,
                    );
                    store_f32(
                        primary_out,
                        stem_phi_base + (feat_dim + col_base) * num_out + out_f,
                        dl,
                    );
                    store_f32(
                        primary_out,
                        stem_phi_base + (feat_dim + col_base + 1) * num_out + out_f,
                        dr,
                    );
                }
            }
        }
        wg_barrier();
    }
}
