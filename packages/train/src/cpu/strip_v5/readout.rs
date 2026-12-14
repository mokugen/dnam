//! Deterministic CPU reference implementation of `readout_downsample_256` (`ASSEMBLE_PHI`,
//! `CONTRACT_DOWNSAMPLE_FWD`, and exact FIR-transpose `DOWNSAMPLE_CONTRACT_ADJ` across `28`
//! features/strip (`8` binomial `L_2` + `8` `L_4` + `12` `L_5`) and `BYPASS_1X`,
//! `HB31_LIVE_2X`, `HB63_2X`, and `HB23_4X_TO_2X`; `ADR-0030`,
//! `ref[train.pipeline.webgpu-scans-and-ozaki]`, `ref[arch.bounce.oversampling]`).

mod filters;

use super::{flush_vec4, flush_zero, load_v4, v4_add_assign, v4_scale};
use crate::error::TrainError;
use crate::gpu::abi::{
    GPU_FEATURES_PER_STRIP, READOUT_DIR_ASSEMBLE_PHI, READOUT_DIR_CONTRACT_DOWNSAMPLE_FWD,
    READOUT_DIR_DOWNSAMPLE_CONTRACT_ADJ, READOUT_FILTER_BYPASS_1X, READOUT_FILTER_HB23_4X_TO_2X,
    READOUT_FLAG_EMIT_S_CORE, READOUT_FLAG_HAS_S_CORE_ADJ, READOUT_FLAG_INCLUDE_DRY_G_DI,
    READOUT_FLAG_MONO_4LANE, READOUT_PARAMS_VEC4_STRIDE, TILE_FRAMES, readout_param_slots,
};
use crate::runner::types::{ReadoutDownsampleInput, ReadoutDownsampleOutput};
use filters::{
    dot8_fixed_tree, dot12_fixed_tree, eval_hb_decimate, eval_l2_binomial_dot8_ch,
    eval_l2_binomial_transpose, eval_total_core_adj,
};

/// Evaluates `readout_downsample_256` deterministically on CPU matching the WGSL kernel.
pub fn run_readout_downsample_cpu(
    input: &ReadoutDownsampleInput<'_>,
) -> Result<ReadoutDownsampleOutput, TrainError> {
    let u = &input.uniforms;
    let num_core = u.num_core_frames as usize;
    let num_out = u.num_out_frames as usize;
    let num_strips = u.num_strips as usize;
    let num_stems = u.num_stems as usize;
    if num_core == 0 || num_out == 0 || num_strips == 0 || num_stems == 0 {
        return Err(TrainError::InvalidDimensions {
            context: "readout_downsample_256",
            expected: 1,
            actual: 0,
        });
    }
    let total_ss = num_stems * num_strips;
    let is_mono = (u.mode_flags & READOUT_FLAG_MONO_4LANE) != 0;
    let include_dry = (u.mode_flags & READOUT_FLAG_INCLUDE_DRY_G_DI) != 0;
    let emit_s_core = (u.mode_flags & READOUT_FLAG_EMIT_S_CORE) != 0;
    let has_s_core_adj = (u.mode_flags & READOUT_FLAG_HAS_S_CORE_ADJ) != 0;
    let filter = u.filter_mode;
    let mode_flags = u.mode_flags;
    let is_decim = filter != READOUT_FILTER_BYPASS_1X;
    let is_master4x = filter == READOUT_FILTER_HB23_4X_TO_2X;
    let ortho_taps_stride = if is_mono { 2_usize } else { 4_usize };
    let l5_taps_stride = if is_mono { 3_usize } else { 6_usize };
    let need_ortho = total_ss * num_core * ortho_taps_stride;
    let need_l5 = total_ss * num_core * l5_taps_stride;
    if input.l2_taps.len() < need_ortho
        || input.l4_taps.len() < need_ortho
        || input.l5_taps.len() < need_l5
    {
        return Err(TrainError::InvalidDimensions {
            context: "readout_downsample_256(taps)",
            expected: need_l5,
            actual: input
                .l2_taps
                .len()
                .min(input.l4_taps.len())
                .min(input.l5_taps.len()),
        });
    }

    match u.dir_mode {
        READOUT_DIR_CONTRACT_DOWNSAMPLE_FWD => {
            if input.readout_params.len() < total_ss * READOUT_PARAMS_VEC4_STRIDE {
                return Err(TrainError::InvalidDimensions {
                    context: "readout_downsample_256(readout_params)",
                    expected: total_ss * READOUT_PARAMS_VEC4_STRIDE,
                    actual: input.readout_params.len(),
                });
            }
            let out_ch = if is_mono { 1 } else { 2 };
            let mut primary_out = vec![0.0_f32; num_stems * num_out * out_ch];
            let mut s_core_out = if emit_s_core {
                vec![[0.0_f32; 4]; num_stems * num_core]
            } else {
                Vec::new()
            };
            let mut sig_l = vec![0.0_f32; num_core];
            let mut sig_r = vec![0.0_f32; num_core];

            for stem_idx in 0..num_stems {
                for m_core in 0..num_core {
                    let mut sum_l = 0.0_f32;
                    let mut sum_r = 0.0_f32;
                    for s in 0..num_strips {
                        let ss_idx = stem_idx * num_strips + s;
                        let pb = ss_idx * READOUT_PARAMS_VEC4_STRIDE;
                        let g_strip =
                            flush_zero(input.readout_params[pb + readout_param_slots::G_STRIP][0]);
                        let f4 = (ss_idx * num_core + m_core) * ortho_taps_stride;
                        let f5 = (ss_idx * num_core + m_core) * l5_taps_stride;
                        let l4_l = dot8_fixed_tree(
                            input.l4_taps[f4],
                            input.l4_taps[f4 + 1],
                            input.readout_params[pb + readout_param_slots::W_L4_L],
                            input.readout_params[pb + readout_param_slots::W_L4_L + 1],
                        );
                        let l5_l = dot12_fixed_tree(
                            input.l5_taps[f5],
                            input.l5_taps[f5 + 1],
                            input.l5_taps[f5 + 2],
                            input.readout_params[pb + readout_param_slots::W_L5_L],
                            input.readout_params[pb + readout_param_slots::W_L5_L + 1],
                            input.readout_params[pb + readout_param_slots::W_L5_L + 2],
                        );
                        let l2_l = eval_l2_binomial_dot8_ch(
                            ss_idx,
                            m_core,
                            num_core,
                            ortho_taps_stride,
                            0,
                            is_master4x,
                            input.l2_taps,
                            input.readout_params[pb + readout_param_slots::W_L2_L],
                            input.readout_params[pb + readout_param_slots::W_L2_L + 1],
                        );
                        sum_l += flush_zero(g_strip * ((l2_l + l4_l) + l5_l));
                        if !is_mono {
                            let l4_r = dot8_fixed_tree(
                                input.l4_taps[f4 + 2],
                                input.l4_taps[f4 + 3],
                                input.readout_params[pb + readout_param_slots::W_L4_R],
                                input.readout_params[pb + readout_param_slots::W_L4_R + 1],
                            );
                            let l5_r = dot12_fixed_tree(
                                input.l5_taps[f5 + 3],
                                input.l5_taps[f5 + 4],
                                input.l5_taps[f5 + 5],
                                input.readout_params[pb + readout_param_slots::W_L5_R],
                                input.readout_params[pb + readout_param_slots::W_L5_R + 1],
                                input.readout_params[pb + readout_param_slots::W_L5_R + 2],
                            );
                            let l2_r = eval_l2_binomial_dot8_ch(
                                ss_idx,
                                m_core,
                                num_core,
                                ortho_taps_stride,
                                2,
                                is_master4x,
                                input.l2_taps,
                                input.readout_params[pb + readout_param_slots::W_L2_R],
                                input.readout_params[pb + readout_param_slots::W_L2_R + 1],
                            );
                            sum_r += flush_zero(g_strip * ((l2_r + l4_r) + l5_r));
                        }
                    }
                    let sl = flush_zero(sum_l);
                    let sr = if is_mono { 0.0 } else { flush_zero(sum_r) };
                    sig_l[m_core] = sl;
                    sig_r[m_core] = sr;
                    if emit_s_core {
                        s_core_out[stem_idx * num_core + m_core] = [sl, sr, 0.0, 0.0];
                    }
                }

                for out_f in 0..num_out {
                    let m0 = if is_decim { out_f << 1 } else { out_f };
                    let yl = eval_hb_decimate(&sig_l, m0, filter, mode_flags);
                    if is_mono {
                        primary_out[stem_idx * num_out + out_f] = yl;
                    } else {
                        let yr = eval_hb_decimate(&sig_r, m0, filter, mode_flags);
                        let ob = (stem_idx * num_out + out_f) * 2;
                        primary_out[ob] = yl;
                        primary_out[ob + 1] = yr;
                    }
                }
            }

            Ok(ReadoutDownsampleOutput {
                primary_out,
                s_core_or_l5_adj_out: s_core_out,
                weight_grads: Vec::new(),
            })
        }
        READOUT_DIR_DOWNSAMPLE_CONTRACT_ADJ => {
            if input.readout_params.len() < total_ss * READOUT_PARAMS_VEC4_STRIDE {
                return Err(TrainError::InvalidDimensions {
                    context: "readout_downsample_256(adj readout_params)",
                    expected: total_ss * READOUT_PARAMS_VEC4_STRIDE,
                    actual: input.readout_params.len(),
                });
            }
            let num_core_tiles = num_core.div_ceil(TILE_FRAMES);
            let l4_section_f32_off = need_ortho * 4;
            let mut primary_out = vec![0.0_f32; 2 * need_ortho * 4];
            let mut l5_adj_out = vec![[0.0_f32; 4]; need_l5];
            let mut weight_grads =
                vec![[0.0_f32; 4]; total_ss * num_core_tiles * READOUT_PARAMS_VEC4_STRIDE];

            let mut up_l = vec![0.0_f32; num_out];
            let mut up_r = vec![0.0_f32; num_out];
            let mut sc_l = Vec::new();
            let mut sc_r = Vec::new();
            if has_s_core_adj {
                sc_l.resize(num_core, 0.0);
                sc_r.resize(num_core, 0.0);
            }

            for stem_idx in 0..num_stems {
                for out_f in 0..num_out {
                    let v = load_v4(input.dry_or_upstream_adj, stem_idx * num_out + out_f);
                    up_l[out_f] = flush_zero(v[0]);
                    up_r[out_f] = if is_mono { 0.0 } else { flush_zero(v[1]) };
                }
                if has_s_core_adj {
                    let sc_base = num_stems * num_out + stem_idx * num_core;
                    for m_core in 0..num_core {
                        let v = load_v4(input.dry_or_upstream_adj, sc_base + m_core);
                        sc_l[m_core] = flush_zero(v[0]);
                        sc_r[m_core] = if is_mono { 0.0 } else { flush_zero(v[1]) };
                    }
                }
                for strip_idx in 0..num_strips {
                    let ss_idx = stem_idx * num_strips + strip_idx;
                    let pb = ss_idx * READOUT_PARAMS_VEC4_STRIDE;
                    let w_l2_l = [
                        input.readout_params[pb + readout_param_slots::W_L2_L],
                        input.readout_params[pb + readout_param_slots::W_L2_L + 1],
                    ];
                    let w_l4_l = [
                        input.readout_params[pb + readout_param_slots::W_L4_L],
                        input.readout_params[pb + readout_param_slots::W_L4_L + 1],
                    ];
                    let w_l5_l = [
                        input.readout_params[pb + readout_param_slots::W_L5_L],
                        input.readout_params[pb + readout_param_slots::W_L5_L + 1],
                        input.readout_params[pb + readout_param_slots::W_L5_L + 2],
                    ];
                    let w_l2_r = [
                        input.readout_params[pb + readout_param_slots::W_L2_R],
                        input.readout_params[pb + readout_param_slots::W_L2_R + 1],
                    ];
                    let w_l4_r = [
                        input.readout_params[pb + readout_param_slots::W_L4_R],
                        input.readout_params[pb + readout_param_slots::W_L4_R + 1],
                    ];
                    let w_l5_r = [
                        input.readout_params[pb + readout_param_slots::W_L5_R],
                        input.readout_params[pb + readout_param_slots::W_L5_R + 1],
                        input.readout_params[pb + readout_param_slots::W_L5_R + 2],
                    ];
                    let g_strip =
                        flush_zero(input.readout_params[pb + readout_param_slots::G_STRIP][0]);

                    for tile_idx in 0..num_core_tiles {
                        let f0 = tile_idx * TILE_FRAMES;
                        let f1 = (f0 + TILE_FRAMES).min(num_core);
                        let mut tile_w = [[0.0_f32; 4]; READOUT_PARAMS_VEC4_STRIDE];
                        for m_core in f0..f1 {
                            let adj_s_l = eval_total_core_adj(
                                &up_l, &sc_l, m_core, num_core, filter, mode_flags,
                            );
                            let adj_s_r = if is_mono {
                                0.0
                            } else {
                                eval_total_core_adj(
                                    &up_r, &sc_r, m_core, num_core, filter, mode_flags,
                                )
                            };
                            let adj_s_l2_l = eval_l2_binomial_transpose(
                                &up_l,
                                &sc_l,
                                m_core,
                                num_core,
                                filter,
                                mode_flags,
                                is_master4x,
                            );
                            let adj_s_l2_r = if !is_mono {
                                eval_l2_binomial_transpose(
                                    &up_r,
                                    &sc_r,
                                    m_core,
                                    num_core,
                                    filter,
                                    mode_flags,
                                    is_master4x,
                                )
                            } else {
                                0.0
                            };

                            let f_ortho = (ss_idx * num_core + m_core) * ortho_taps_stride;
                            let f_l5 = (ss_idx * num_core + m_core) * l5_taps_stride;
                            let adj_ro_0_l = adj_s_l * g_strip;
                            let adj_ro_l2_l = adj_s_l2_l * g_strip;
                            for g_i in 0..2 {
                                v4_add_assign(
                                    &mut tile_w[readout_param_slots::W_L2_L + g_i],
                                    v4_scale(input.l2_taps[f_ortho + g_i], adj_ro_l2_l),
                                );
                                v4_add_assign(
                                    &mut tile_w[readout_param_slots::W_L4_L + g_i],
                                    v4_scale(input.l4_taps[f_ortho + g_i], adj_ro_0_l),
                                );
                                let v2 = flush_vec4(v4_scale(w_l2_l[g_i], adj_ro_l2_l));
                                let p2 = (f_ortho + g_i) * 4;
                                primary_out[p2..p2 + 4].copy_from_slice(&v2);
                                let v4 = flush_vec4(v4_scale(w_l4_l[g_i], adj_ro_0_l));
                                let p4 = l4_section_f32_off + (f_ortho + g_i) * 4;
                                primary_out[p4..p4 + 4].copy_from_slice(&v4);
                            }
                            for g_i in 0..3 {
                                v4_add_assign(
                                    &mut tile_w[readout_param_slots::W_L5_L + g_i],
                                    v4_scale(input.l5_taps[f_l5 + g_i], adj_ro_0_l),
                                );
                                l5_adj_out[f_l5 + g_i] =
                                    flush_vec4(v4_scale(w_l5_l[g_i], adj_ro_0_l));
                            }
                            let l4_val_l = dot8_fixed_tree(
                                input.l4_taps[f_ortho],
                                input.l4_taps[f_ortho + 1],
                                w_l4_l[0],
                                w_l4_l[1],
                            );
                            let l5_val_l = dot12_fixed_tree(
                                input.l5_taps[f_l5],
                                input.l5_taps[f_l5 + 1],
                                input.l5_taps[f_l5 + 2],
                                w_l5_l[0],
                                w_l5_l[1],
                                w_l5_l[2],
                            );
                            let l2_del_l = eval_l2_binomial_dot8_ch(
                                ss_idx,
                                m_core,
                                num_core,
                                ortho_taps_stride,
                                0,
                                is_master4x,
                                input.l2_taps,
                                w_l2_l[0],
                                w_l2_l[1],
                            );
                            tile_w[readout_param_slots::G_STRIP][0] +=
                                adj_s_l * ((l2_del_l + l4_val_l) + l5_val_l);

                            if !is_mono {
                                let adj_ro_0_r = adj_s_r * g_strip;
                                let adj_ro_l2_r = adj_s_l2_r * g_strip;
                                for g_i in 0..2 {
                                    v4_add_assign(
                                        &mut tile_w[readout_param_slots::W_L2_R + g_i],
                                        v4_scale(input.l2_taps[f_ortho + 2 + g_i], adj_ro_l2_r),
                                    );
                                    v4_add_assign(
                                        &mut tile_w[readout_param_slots::W_L4_R + g_i],
                                        v4_scale(input.l4_taps[f_ortho + 2 + g_i], adj_ro_0_r),
                                    );
                                    let v2 = flush_vec4(v4_scale(w_l2_r[g_i], adj_ro_l2_r));
                                    let p2 = (f_ortho + 2 + g_i) * 4;
                                    primary_out[p2..p2 + 4].copy_from_slice(&v2);
                                    let v4 = flush_vec4(v4_scale(w_l4_r[g_i], adj_ro_0_r));
                                    let p4 = l4_section_f32_off + (f_ortho + 2 + g_i) * 4;
                                    primary_out[p4..p4 + 4].copy_from_slice(&v4);
                                }
                                for g_i in 0..3 {
                                    v4_add_assign(
                                        &mut tile_w[readout_param_slots::W_L5_R + g_i],
                                        v4_scale(input.l5_taps[f_l5 + 3 + g_i], adj_ro_0_r),
                                    );
                                    l5_adj_out[f_l5 + 3 + g_i] =
                                        flush_vec4(v4_scale(w_l5_r[g_i], adj_ro_0_r));
                                }
                                let l4_val_r = dot8_fixed_tree(
                                    input.l4_taps[f_ortho + 2],
                                    input.l4_taps[f_ortho + 3],
                                    w_l4_r[0],
                                    w_l4_r[1],
                                );
                                let l5_val_r = dot12_fixed_tree(
                                    input.l5_taps[f_l5 + 3],
                                    input.l5_taps[f_l5 + 4],
                                    input.l5_taps[f_l5 + 5],
                                    w_l5_r[0],
                                    w_l5_r[1],
                                    w_l5_r[2],
                                );
                                let l2_del_r = eval_l2_binomial_dot8_ch(
                                    ss_idx,
                                    m_core,
                                    num_core,
                                    ortho_taps_stride,
                                    2,
                                    is_master4x,
                                    input.l2_taps,
                                    w_l2_r[0],
                                    w_l2_r[1],
                                );
                                tile_w[readout_param_slots::G_STRIP][0] +=
                                    adj_s_r * ((l2_del_r + l4_val_r) + l5_val_r);
                            }
                        }
                        let gb = (ss_idx * num_core_tiles + tile_idx) * READOUT_PARAMS_VEC4_STRIDE;
                        for slot in 0..READOUT_PARAMS_VEC4_STRIDE {
                            weight_grads[gb + slot] = flush_vec4(tile_w[slot]);
                        }
                    }
                }
            }

            Ok(ReadoutDownsampleOutput {
                primary_out,
                s_core_or_l5_adj_out: l5_adj_out,
                weight_grads,
            })
        }
        READOUT_DIR_ASSEMBLE_PHI => {
            let feat_dim = u.feature_dim as usize;
            let min_dim = num_strips * GPU_FEATURES_PER_STRIP
                + if include_dry {
                    if is_mono { 1 } else { 2 }
                } else {
                    0
                };
            if feat_dim < min_dim {
                return Err(TrainError::InvalidDimensions {
                    context: "readout_downsample_256(feature_dim)",
                    expected: min_dim,
                    actual: feat_dim,
                });
            }
            let ch_planes = if is_mono { 1 } else { 2 };
            let mut primary_out = vec![0.0_f32; num_stems * ch_planes * feat_dim * num_out];
            let mut col_l = vec![0.0_f32; num_core];
            let mut col_r = vec![0.0_f32; num_core];

            for stem_idx in 0..num_stems {
                let stem_phi_base = stem_idx * ch_planes * feat_dim * num_out;
                for strip_idx in 0..num_strips {
                    let ss_idx = stem_idx * num_strips + strip_idx;
                    for feat_k in 0..GPU_FEATURES_PER_STRIP {
                        for m_core in 0..num_core {
                            if feat_k < 8 {
                                let tap_group = feat_k >> 2;
                                let lane = feat_k & 3;
                                let load_at = |lag: usize| -> (f32, f32) {
                                    if m_core >= lag {
                                        let fb = (ss_idx * num_core + (m_core - lag))
                                            * ortho_taps_stride;
                                        (
                                            flush_zero(input.l2_taps[fb + tap_group][lane]),
                                            if is_mono {
                                                0.0
                                            } else {
                                                flush_zero(input.l2_taps[fb + 2 + tap_group][lane])
                                            },
                                        )
                                    } else {
                                        (0.0, 0.0)
                                    }
                                };
                                if is_master4x {
                                    let (l0, r0) = load_at(0);
                                    let (l1, r1) = load_at(1);
                                    let (l2, r2) = load_at(2);
                                    let (l3, r3) = load_at(3);
                                    let (l4, r4) = load_at(4);
                                    col_l[m_core] = flush_zero(
                                        0.0625 * ((l0 + l4) + 4.0 * (l1 + l3) + 6.0 * l2),
                                    );
                                    col_r[m_core] = flush_zero(
                                        0.0625 * ((r0 + r4) + 4.0 * (r1 + r3) + 6.0 * r2),
                                    );
                                } else {
                                    let (l0, r0) = load_at(0);
                                    let (l1, r1) = load_at(1);
                                    let (l2, r2) = load_at(2);
                                    col_l[m_core] = flush_zero(0.25 * ((l0 + l2) + 2.0 * l1));
                                    col_r[m_core] = flush_zero(0.25 * ((r0 + r2) + 2.0 * r1));
                                }
                            } else if feat_k < 16 {
                                let local_k = feat_k - 8;
                                let tap_group = local_k >> 2;
                                let lane = local_k & 3;
                                let fb = (ss_idx * num_core + m_core) * ortho_taps_stride;
                                col_l[m_core] = flush_zero(input.l4_taps[fb + tap_group][lane]);
                                col_r[m_core] = if is_mono {
                                    0.0
                                } else {
                                    flush_zero(input.l4_taps[fb + 2 + tap_group][lane])
                                };
                            } else {
                                let local_k = feat_k - 16;
                                let tap_group = local_k >> 2;
                                let lane = local_k & 3;
                                let fb = (ss_idx * num_core + m_core) * l5_taps_stride;
                                col_l[m_core] = flush_zero(input.l5_taps[fb + tap_group][lane]);
                                col_r[m_core] = if is_mono {
                                    0.0
                                } else {
                                    flush_zero(input.l5_taps[fb + 3 + tap_group][lane])
                                };
                            }
                        }
                        let col = strip_idx * GPU_FEATURES_PER_STRIP + feat_k;
                        for out_f in 0..num_out {
                            let m0 = if is_decim { out_f << 1 } else { out_f };
                            primary_out[stem_phi_base + col * num_out + out_f] =
                                eval_hb_decimate(&col_l, m0, filter, mode_flags);
                            if !is_mono {
                                primary_out[stem_phi_base + (feat_dim + col) * num_out + out_f] =
                                    eval_hb_decimate(&col_r, m0, filter, mode_flags);
                            }
                        }
                    }
                }
                if include_dry {
                    let col_base = num_strips * GPU_FEATURES_PER_STRIP;
                    for m_core in 0..num_core {
                        let d = load_v4(input.dry_or_upstream_adj, stem_idx * num_core + m_core);
                        col_l[m_core] = flush_zero(d[0]);
                        col_r[m_core] = if is_mono { 0.0 } else { flush_zero(d[1]) };
                    }
                    for out_f in 0..num_out {
                        let m0 = if is_decim { out_f << 1 } else { out_f };
                        let dl = eval_hb_decimate(&col_l, m0, filter, mode_flags);
                        primary_out[stem_phi_base + col_base * num_out + out_f] = dl;
                        if !is_mono {
                            let dr = eval_hb_decimate(&col_r, m0, filter, mode_flags);
                            primary_out[stem_phi_base + (col_base + 1) * num_out + out_f] = dr;
                            primary_out[stem_phi_base + (feat_dim + col_base) * num_out + out_f] =
                                dl;
                            primary_out
                                [stem_phi_base + (feat_dim + col_base + 1) * num_out + out_f] = dr;
                        }
                    }
                }
            }

            Ok(ReadoutDownsampleOutput {
                primary_out,
                s_core_or_l5_adj_out: Vec::new(),
                weight_grads: Vec::new(),
            })
        }
        other => Err(TrainError::InvalidDimensions {
            context: "readout_downsample_256(dir_mode)",
            expected: READOUT_DIR_DOWNSAMPLE_CONTRACT_ADJ as usize,
            actual: other as usize,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::abi::{
        READOUT_FILTER_HB31_LIVE_2X, READOUT_FILTER_HB63_2X, ReadoutDownsampleUniforms,
    };

    #[test]
    fn test_readout_cpu_fwd_adj_inner_product_and_validation() {
        let num_core = 128_usize;
        let num_out = 64_usize;
        let mut l2 = vec![[0.0_f32; 4]; num_core * 4];
        let mut l4 = vec![[0.0_f32; 4]; num_core * 4];
        let mut l5 = vec![[0.0_f32; 4]; num_core * 6];
        for (i, v) in l2.iter_mut().enumerate() {
            let t = i as f32 * 0.07;
            *v = [t.sin(), t.cos(), (0.5 * t).sin(), -(0.3 * t).cos()];
        }
        for (i, v) in l4.iter_mut().enumerate() {
            let t = i as f32 * 0.11;
            *v = [t.cos(), -t.sin(), (0.7 * t).cos(), (0.4 * t).sin()];
        }
        for (i, v) in l5.iter_mut().enumerate() {
            let t = i as f32 * 0.17;
            *v = [
                (0.9 * t).sin(),
                (0.6 * t).cos(),
                -(0.4 * t).sin(),
                (0.3 * t).cos(),
            ];
        }
        let mut params = [[0.0_f32; 4]; READOUT_PARAMS_VEC4_STRIDE];
        for (s, dst) in params.iter_mut().take(14).enumerate() {
            *dst = [0.2 + 0.02 * s as f32, -0.15, 0.12, -0.08];
        }
        params[readout_param_slots::G_STRIP] = [0.85, 0.0, 0.0, 0.0];
        let mut up_with_sc: Vec<[f32; 4]> = (0..num_out)
            .map(|n| [(n as f32 * 0.13).sin(), (n as f32 * 0.19).cos(), 0.0, 0.0])
            .collect();
        for m in 0..num_core {
            up_with_sc.push([
                0.25 * (m as f32 * 0.09).cos(),
                -0.2 * (m as f32 * 0.15).sin(),
                0.0,
                0.0,
            ]);
        }

        for filter in [
            READOUT_FILTER_HB31_LIVE_2X,
            READOUT_FILTER_HB63_2X,
            READOUT_FILTER_HB23_4X_TO_2X,
        ] {
            let fwd = run_readout_downsample_cpu(&ReadoutDownsampleInput {
                uniforms: ReadoutDownsampleUniforms {
                    num_core_frames: num_core as u32,
                    num_out_frames: num_out as u32,
                    num_strips: 1,
                    num_stems: 1,
                    dir_mode: READOUT_DIR_CONTRACT_DOWNSAMPLE_FWD,
                    filter_mode: filter,
                    mode_flags: READOUT_FLAG_EMIT_S_CORE,
                    feature_dim: 28,
                },
                l2_taps: &l2,
                l4_taps: &l4,
                l5_taps: &l5,
                readout_params: &params,
                dry_or_upstream_adj: &[],
            })
            .unwrap();
            let adj = run_readout_downsample_cpu(&ReadoutDownsampleInput {
                uniforms: ReadoutDownsampleUniforms {
                    num_core_frames: num_core as u32,
                    num_out_frames: num_out as u32,
                    num_strips: 1,
                    num_stems: 1,
                    dir_mode: READOUT_DIR_DOWNSAMPLE_CONTRACT_ADJ,
                    filter_mode: filter,
                    mode_flags: READOUT_FLAG_HAS_S_CORE_ADJ,
                    feature_dim: 28,
                },
                l2_taps: &l2,
                l4_taps: &l4,
                l5_taps: &l5,
                readout_params: &params,
                dry_or_upstream_adj: &up_with_sc,
            })
            .unwrap();
            let lhs_y: f64 = (0..num_out)
                .map(|n| {
                    f64::from(fwd.primary_out[2 * n]) * f64::from(up_with_sc[n][0])
                        + f64::from(fwd.primary_out[2 * n + 1]) * f64::from(up_with_sc[n][1])
                })
                .sum();
            let lhs_sc: f64 = (0..num_core)
                .map(|m| {
                    f64::from(fwd.s_core_or_l5_adj_out[m][0])
                        * f64::from(up_with_sc[num_out + m][0])
                        + f64::from(fwd.s_core_or_l5_adj_out[m][1])
                            * f64::from(up_with_sc[num_out + m][1])
                })
                .sum();
            let lhs = lhs_y + lhs_sc;
            let l4_off = l2.len() * 4;
            let mut rhs = 0.0_f64;
            for i in 0..l2.len() {
                for lane in 0..4 {
                    rhs += f64::from(l2[i][lane]) * f64::from(adj.primary_out[i * 4 + lane])
                        + f64::from(l4[i][lane])
                            * f64::from(adj.primary_out[l4_off + i * 4 + lane]);
                }
            }
            for i in 0..l5.len() {
                for lane in 0..4 {
                    rhs += f64::from(l5[i][lane]) * f64::from(adj.s_core_or_l5_adj_out[i][lane]);
                }
            }
            assert!((lhs - rhs).abs() <= 1.0e-4 * lhs.abs().max(1.0));
        }

        assert!(
            run_readout_downsample_cpu(&ReadoutDownsampleInput {
                uniforms: ReadoutDownsampleUniforms {
                    num_core_frames: 0,
                    num_out_frames: 0,
                    num_strips: 1,
                    num_stems: 1,
                    dir_mode: READOUT_DIR_CONTRACT_DOWNSAMPLE_FWD,
                    filter_mode: READOUT_FILTER_BYPASS_1X,
                    mode_flags: 0,
                    feature_dim: 28,
                },
                l2_taps: &[],
                l4_taps: &[],
                l5_taps: &[],
                readout_params: &[],
                dry_or_upstream_adj: &[],
            })
            .is_err()
        );

        let l2_mo = vec![[0.1_f32; 4]; num_core * 2];
        let l4_mo = vec![[0.2_f32; 4]; num_core * 2];
        let l5_mo = vec![[0.15_f32; 4]; num_core * 3];
        let dry_in = vec![[0.3_f32, -0.2, 0.0, 0.0]; num_core];
        let u_base = ReadoutDownsampleUniforms {
            num_core_frames: num_core as u32,
            num_out_frames: num_core as u32,
            num_strips: 1,
            num_stems: 1,
            dir_mode: READOUT_DIR_CONTRACT_DOWNSAMPLE_FWD,
            filter_mode: READOUT_FILTER_BYPASS_1X,
            mode_flags: READOUT_FLAG_MONO_4LANE,
            feature_dim: 29,
        };
        let mo_fwd = run_readout_downsample_cpu(&ReadoutDownsampleInput {
            uniforms: u_base,
            l2_taps: &l2_mo,
            l4_taps: &l4_mo,
            l5_taps: &l5_mo,
            readout_params: &params,
            dry_or_upstream_adj: &[],
        })
        .unwrap();
        assert_eq!(mo_fwd.primary_out.len(), num_core);
        let mo_adj = run_readout_downsample_cpu(&ReadoutDownsampleInput {
            uniforms: ReadoutDownsampleUniforms {
                dir_mode: READOUT_DIR_DOWNSAMPLE_CONTRACT_ADJ,
                ..u_base
            },
            l2_taps: &l2_mo,
            l4_taps: &l4_mo,
            l5_taps: &l5_mo,
            readout_params: &params,
            dry_or_upstream_adj: &dry_in,
        })
        .unwrap();
        assert_eq!(mo_adj.s_core_or_l5_adj_out.len(), num_core * 3);
        let mo_phi = run_readout_downsample_cpu(&ReadoutDownsampleInput {
            uniforms: ReadoutDownsampleUniforms {
                dir_mode: READOUT_DIR_ASSEMBLE_PHI,
                mode_flags: READOUT_FLAG_MONO_4LANE | READOUT_FLAG_INCLUDE_DRY_G_DI,
                ..u_base
            },
            l2_taps: &l2_mo,
            l4_taps: &l4_mo,
            l5_taps: &l5_mo,
            readout_params: &[],
            dry_or_upstream_adj: &dry_in,
        })
        .unwrap();
        assert_eq!(mo_phi.primary_out.len(), 29 * num_core);
        let st_phi = run_readout_downsample_cpu(&ReadoutDownsampleInput {
            uniforms: ReadoutDownsampleUniforms {
                dir_mode: READOUT_DIR_ASSEMBLE_PHI,
                mode_flags: READOUT_FLAG_INCLUDE_DRY_G_DI,
                feature_dim: 30,
                ..u_base
            },
            l2_taps: &l2,
            l4_taps: &l4,
            l5_taps: &l5,
            readout_params: &[],
            dry_or_upstream_adj: &dry_in,
        })
        .unwrap();
        assert_eq!(st_phi.primary_out.len(), 2 * 30 * num_core);

        assert!(
            run_readout_downsample_cpu(&ReadoutDownsampleInput {
                uniforms: u_base,
                l2_taps: &l2_mo[..2],
                l4_taps: &l4_mo,
                l5_taps: &l5_mo,
                readout_params: &params,
                dry_or_upstream_adj: &[],
            })
            .is_err()
        );
        assert!(
            run_readout_downsample_cpu(&ReadoutDownsampleInput {
                uniforms: u_base,
                l2_taps: &l2_mo,
                l4_taps: &l4_mo,
                l5_taps: &l5_mo,
                readout_params: &params[..2],
                dry_or_upstream_adj: &[],
            })
            .is_err()
        );
        assert!(
            run_readout_downsample_cpu(&ReadoutDownsampleInput {
                uniforms: ReadoutDownsampleUniforms {
                    dir_mode: READOUT_DIR_DOWNSAMPLE_CONTRACT_ADJ,
                    ..u_base
                },
                l2_taps: &l2_mo,
                l4_taps: &l4_mo,
                l5_taps: &l5_mo,
                readout_params: &params[..2],
                dry_or_upstream_adj: &[],
            })
            .is_err()
        );
        assert!(
            run_readout_downsample_cpu(&ReadoutDownsampleInput {
                uniforms: ReadoutDownsampleUniforms {
                    dir_mode: READOUT_DIR_ASSEMBLE_PHI,
                    mode_flags: READOUT_FLAG_INCLUDE_DRY_G_DI,
                    feature_dim: 28,
                    ..u_base
                },
                l2_taps: &l2,
                l4_taps: &l4,
                l5_taps: &l5,
                readout_params: &[],
                dry_or_upstream_adj: &[],
            })
            .is_err()
        );
        assert!(
            run_readout_downsample_cpu(&ReadoutDownsampleInput {
                uniforms: ReadoutDownsampleUniforms {
                    dir_mode: 99,
                    ..u_base
                },
                l2_taps: &l2_mo,
                l4_taps: &l4_mo,
                l5_taps: &l5_mo,
                readout_params: &params,
                dry_or_upstream_adj: &[],
            })
            .is_err()
        );
    }
}
