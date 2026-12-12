//! Deterministic CPU reference implementation of `readout_downsample_256` (`ASSEMBLE_PHI`,
//! `CONTRACT_DOWNSAMPLE_FWD`, and exact FIR-transpose `DOWNSAMPLE_CONTRACT_ADJ` across
//! `BYPASS_1X`, `HB31_LIVE_2X`, `HB63_2X`, and `HB23_4X_TO_2X`; `ADR-0030`,
//! `ref[train.pipeline.webgpu-scans-and-ozaki]`, `ref[arch.bounce.oversampling]`).

use dnam_kernels::{
    HB23_DN_ODD_TAPS_OUTER, HB23_HALF_ORDER, HB23_ODD_TAP_COUNT, HB31_DN_ODD_TAPS_OUTER,
    HB31_HALF_ORDER, HB31_ODD_TAP_COUNT, HB63_DN_ODD_TAPS_OUTER, HB63_HALF_ORDER,
    HB63_ODD_TAP_COUNT,
};

use super::{flush_vec4, flush_zero, load_v4, v4_add_assign, v4_scale};
use crate::error::TrainError;
use crate::gpu::abi::{
    READOUT_DIR_ASSEMBLE_PHI, READOUT_DIR_CONTRACT_DOWNSAMPLE_FWD,
    READOUT_DIR_DOWNSAMPLE_CONTRACT_ADJ, READOUT_FILTER_BYPASS_1X, READOUT_FILTER_HB23_4X_TO_2X,
    READOUT_FILTER_HB31_LIVE_2X, READOUT_FILTER_HB63_2X, READOUT_FLAG_INCLUDE_DRY_G_DI,
    READOUT_FLAG_MONO_4LANE, READOUT_PARAMS_VEC4_STRIDE, TILE_FRAMES,
};
use crate::runner::types::{ReadoutDownsampleInput, ReadoutDownsampleOutput};

#[inline(always)]
fn dot12_fixed_tree(
    lp: [f32; 4],
    bp: [f32; 4],
    hp: [f32; 4],
    w_lp: [f32; 4],
    w_bp: [f32; 4],
    w_hp: [f32; 4],
) -> f32 {
    let a0 = lp[0] * w_lp[0] + bp[0] * w_bp[0] + hp[0] * w_hp[0];
    let a1 = lp[1] * w_lp[1] + bp[1] * w_bp[1] + hp[1] * w_hp[1];
    let a2 = lp[2] * w_lp[2] + bp[2] * w_bp[2] + hp[2] * w_hp[2];
    let a3 = lp[3] * w_lp[3] + bp[3] * w_bp[3] + hp[3] * w_hp[3];
    (a0 + a1) + (a2 + a3)
}

#[inline(always)]
fn sample_at(buf: &[f32], idx: isize) -> f32 {
    if idx < 0 || (idx as usize) >= buf.len() {
        0.0
    } else {
        buf[idx as usize]
    }
}

#[inline(always)]
fn eval_hb_decimate(sig: &[f32], m0: usize, filter_mode: u32) -> f32 {
    let m0_i = m0 as isize;
    match filter_mode {
        READOUT_FILTER_HB31_LIVE_2X => {
            let d = HB31_DN_ODD_TAPS_OUTER;
            let h = HB31_HALF_ORDER as isize;
            let mut out = 0.5 * sample_at(sig, m0_i - h)
                + d[0] * (sample_at(sig, m0_i) + sample_at(sig, m0_i - 2 * h));
            for k in 1..HB31_ODD_TAP_COUNT {
                let k2 = (2 * k) as isize;
                out += d[k] * (sample_at(sig, m0_i - k2) + sample_at(sig, m0_i - (2 * h - k2)));
            }
            flush_zero(out)
        }
        READOUT_FILTER_HB63_2X => {
            let d = HB63_DN_ODD_TAPS_OUTER;
            let h = HB63_HALF_ORDER as isize;
            let mut out = 0.5 * sample_at(sig, m0_i - h)
                + d[0] * (sample_at(sig, m0_i) + sample_at(sig, m0_i - 2 * h));
            for k in 1..HB63_ODD_TAP_COUNT {
                let k2 = (2 * k) as isize;
                out += d[k] * (sample_at(sig, m0_i - k2) + sample_at(sig, m0_i - (2 * h - k2)));
            }
            flush_zero(out)
        }
        READOUT_FILTER_HB23_4X_TO_2X => {
            let d = HB23_DN_ODD_TAPS_OUTER;
            let h = HB23_HALF_ORDER as isize;
            let mut out = 0.5 * sample_at(sig, m0_i - h)
                + d[0] * (sample_at(sig, m0_i) + sample_at(sig, m0_i - 2 * h));
            for k in 1..HB23_ODD_TAP_COUNT {
                let k2 = (2 * k) as isize;
                out += d[k] * (sample_at(sig, m0_i - k2) + sample_at(sig, m0_i - (2 * h - k2)));
            }
            flush_zero(out)
        }
        _ => flush_zero(sample_at(sig, m0_i)),
    }
}

#[inline(always)]
fn eval_hb_transpose(adj_y: &[f32], m_core: usize, filter_mode: u32) -> f32 {
    if filter_mode == READOUT_FILTER_BYPASS_1X {
        return flush_zero(adj_y.get(m_core).copied().unwrap_or(0.0));
    }
    let is_odd = (m_core & 1) != 0;
    match filter_mode {
        READOUT_FILTER_HB31_LIVE_2X => {
            if is_odd {
                let n = (m_core + HB31_HALF_ORDER) >> 1;
                flush_zero(0.5 * adj_y.get(n).copied().unwrap_or(0.0))
            } else {
                let half_m = m_core >> 1;
                let mut acc = 0.0_f32;
                for (k, &dk) in HB31_DN_ODD_TAPS_OUTER.iter().enumerate() {
                    let a = adj_y.get(half_m + k).copied().unwrap_or(0.0);
                    let b = adj_y
                        .get(half_m + HB31_HALF_ORDER - k)
                        .copied()
                        .unwrap_or(0.0);
                    acc += dk * (a + b);
                }
                flush_zero(acc)
            }
        }
        READOUT_FILTER_HB63_2X => {
            if is_odd {
                let n = (m_core + HB63_HALF_ORDER) >> 1;
                flush_zero(0.5 * adj_y.get(n).copied().unwrap_or(0.0))
            } else {
                let half_m = m_core >> 1;
                let mut acc = 0.0_f32;
                for (k, &dk) in HB63_DN_ODD_TAPS_OUTER.iter().enumerate() {
                    let a = adj_y.get(half_m + k).copied().unwrap_or(0.0);
                    let b = adj_y
                        .get(half_m + HB63_HALF_ORDER - k)
                        .copied()
                        .unwrap_or(0.0);
                    acc += dk * (a + b);
                }
                flush_zero(acc)
            }
        }
        READOUT_FILTER_HB23_4X_TO_2X => {
            if is_odd {
                let n = (m_core + HB23_HALF_ORDER) >> 1;
                flush_zero(0.5 * adj_y.get(n).copied().unwrap_or(0.0))
            } else {
                let half_m = m_core >> 1;
                let mut acc = 0.0_f32;
                for (k, &dk) in HB23_DN_ODD_TAPS_OUTER.iter().enumerate() {
                    let a = adj_y.get(half_m + k).copied().unwrap_or(0.0);
                    let b = adj_y
                        .get(half_m + HB23_HALF_ORDER - k)
                        .copied()
                        .unwrap_or(0.0);
                    acc += dk * (a + b);
                }
                flush_zero(acc)
            }
        }
        _ => 0.0,
    }
}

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
    let filter = u.filter_mode;
    let is_decim = filter != READOUT_FILTER_BYPASS_1X;
    let l2_delay = if filter == READOUT_FILTER_HB23_4X_TO_2X {
        2_usize
    } else {
        1_usize
    };
    let taps_stride = if is_mono { 3_usize } else { 6_usize };
    let need_taps = total_ss * num_core * taps_stride;
    if input.l2_taps.len() < need_taps || input.l4_taps.len() < need_taps {
        return Err(TrainError::InvalidDimensions {
            context: "readout_downsample_256(taps)",
            expected: need_taps,
            actual: input.l2_taps.len().min(input.l4_taps.len()),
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
            let mut sig_l = vec![0.0_f32; num_core];
            let mut sig_r = vec![0.0_f32; num_core];

            for stem_idx in 0..num_stems {
                for m_core in 0..num_core {
                    let mut sum_l = 0.0_f32;
                    let mut sum_r = 0.0_f32;
                    for s in 0..num_strips {
                        let ss_idx = stem_idx * num_strips + s;
                        let pb = ss_idx * READOUT_PARAMS_VEC4_STRIDE;
                        let g_strip = flush_zero(input.readout_params[pb + 12][0]);
                        let f4 = (ss_idx * num_core + m_core) * taps_stride;
                        let l4_l = dot12_fixed_tree(
                            input.l4_taps[f4],
                            input.l4_taps[f4 + 1],
                            input.l4_taps[f4 + 2],
                            input.readout_params[pb + 3],
                            input.readout_params[pb + 4],
                            input.readout_params[pb + 5],
                        );
                        let l2_l = if m_core >= l2_delay {
                            let f2 = (ss_idx * num_core + (m_core - l2_delay)) * taps_stride;
                            dot12_fixed_tree(
                                input.l2_taps[f2],
                                input.l2_taps[f2 + 1],
                                input.l2_taps[f2 + 2],
                                input.readout_params[pb],
                                input.readout_params[pb + 1],
                                input.readout_params[pb + 2],
                            )
                        } else {
                            0.0
                        };
                        sum_l += flush_zero(g_strip * (l2_l + l4_l));
                        if !is_mono {
                            let l4_r = dot12_fixed_tree(
                                input.l4_taps[f4 + 3],
                                input.l4_taps[f4 + 4],
                                input.l4_taps[f4 + 5],
                                input.readout_params[pb + 9],
                                input.readout_params[pb + 10],
                                input.readout_params[pb + 11],
                            );
                            let l2_r = if m_core >= l2_delay {
                                let f2 = (ss_idx * num_core + (m_core - l2_delay)) * taps_stride;
                                dot12_fixed_tree(
                                    input.l2_taps[f2 + 3],
                                    input.l2_taps[f2 + 4],
                                    input.l2_taps[f2 + 5],
                                    input.readout_params[pb + 6],
                                    input.readout_params[pb + 7],
                                    input.readout_params[pb + 8],
                                )
                            } else {
                                0.0
                            };
                            sum_r += flush_zero(g_strip * (l2_r + l4_r));
                        }
                    }
                    sig_l[m_core] = flush_zero(sum_l);
                    sig_r[m_core] = flush_zero(sum_r);
                }

                for out_f in 0..num_out {
                    let m0 = if is_decim { out_f << 1 } else { out_f };
                    let yl = eval_hb_decimate(&sig_l, m0, filter);
                    if is_mono {
                        primary_out[stem_idx * num_out + out_f] = yl;
                    } else {
                        let yr = eval_hb_decimate(&sig_r, m0, filter);
                        let ob = (stem_idx * num_out + out_f) * 2;
                        primary_out[ob] = yl;
                        primary_out[ob + 1] = yr;
                    }
                }
            }

            Ok(ReadoutDownsampleOutput {
                primary_out,
                l4_adj_out: Vec::new(),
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
            let mut primary_out = vec![0.0_f32; need_taps * 4];
            let mut l4_adj_out = vec![[0.0_f32; 4]; need_taps];
            let mut weight_grads =
                vec![[0.0_f32; 4]; total_ss * num_core_tiles * READOUT_PARAMS_VEC4_STRIDE];

            let mut up_l = vec![0.0_f32; num_out];
            let mut up_r = vec![0.0_f32; num_out];
            for stem_idx in 0..num_stems {
                for out_f in 0..num_out {
                    let v = load_v4(input.dry_or_upstream_adj, stem_idx * num_out + out_f);
                    up_l[out_f] = flush_zero(v[0]);
                    up_r[out_f] = if is_mono { 0.0 } else { flush_zero(v[1]) };
                }
                for strip_idx in 0..num_strips {
                    let ss_idx = stem_idx * num_strips + strip_idx;
                    let pb = ss_idx * READOUT_PARAMS_VEC4_STRIDE;
                    let w_l2_l = [
                        input.readout_params[pb],
                        input.readout_params[pb + 1],
                        input.readout_params[pb + 2],
                    ];
                    let w_l4_l = [
                        input.readout_params[pb + 3],
                        input.readout_params[pb + 4],
                        input.readout_params[pb + 5],
                    ];
                    let w_l2_r = [
                        input.readout_params[pb + 6],
                        input.readout_params[pb + 7],
                        input.readout_params[pb + 8],
                    ];
                    let w_l4_r = [
                        input.readout_params[pb + 9],
                        input.readout_params[pb + 10],
                        input.readout_params[pb + 11],
                    ];
                    let g_strip = flush_zero(input.readout_params[pb + 12][0]);

                    for tile_idx in 0..num_core_tiles {
                        let f0 = tile_idx * TILE_FRAMES;
                        let f1 = (f0 + TILE_FRAMES).min(num_core);
                        let mut tile_w = [[0.0_f32; 4]; READOUT_PARAMS_VEC4_STRIDE];
                        for m_core in f0..f1 {
                            let adj_s_l = eval_hb_transpose(&up_l, m_core, filter);
                            let adj_s_r = if is_mono {
                                0.0
                            } else {
                                eval_hb_transpose(&up_r, m_core, filter)
                            };
                            let adj_s_l2_l = if m_core + l2_delay < num_core {
                                eval_hb_transpose(&up_l, m_core + l2_delay, filter)
                            } else {
                                0.0
                            };
                            let adj_s_l2_r = if !is_mono && m_core + l2_delay < num_core {
                                eval_hb_transpose(&up_r, m_core + l2_delay, filter)
                            } else {
                                0.0
                            };

                            let f_base = (ss_idx * num_core + m_core) * taps_stride;
                            let adj_ro_l4_l = adj_s_l * g_strip;
                            let adj_ro_l2_l = adj_s_l2_l * g_strip;
                            for g_i in 0..3 {
                                v4_add_assign(
                                    &mut tile_w[g_i],
                                    v4_scale(input.l2_taps[f_base + g_i], adj_ro_l2_l),
                                );
                                v4_add_assign(
                                    &mut tile_w[3 + g_i],
                                    v4_scale(input.l4_taps[f_base + g_i], adj_ro_l4_l),
                                );
                                l4_adj_out[f_base + g_i] =
                                    flush_vec4(v4_scale(w_l4_l[g_i], adj_ro_l4_l));
                                let v2 = flush_vec4(v4_scale(w_l2_l[g_i], adj_ro_l2_l));
                                let p4 = (f_base + g_i) * 4;
                                primary_out[p4..p4 + 4].copy_from_slice(&v2);
                            }
                            let l4_val_l = dot12_fixed_tree(
                                input.l4_taps[f_base],
                                input.l4_taps[f_base + 1],
                                input.l4_taps[f_base + 2],
                                w_l4_l[0],
                                w_l4_l[1],
                                w_l4_l[2],
                            );
                            let l2_del_l = if m_core >= l2_delay {
                                let f2 = (ss_idx * num_core + (m_core - l2_delay)) * taps_stride;
                                dot12_fixed_tree(
                                    input.l2_taps[f2],
                                    input.l2_taps[f2 + 1],
                                    input.l2_taps[f2 + 2],
                                    w_l2_l[0],
                                    w_l2_l[1],
                                    w_l2_l[2],
                                )
                            } else {
                                0.0
                            };
                            tile_w[12][0] += adj_s_l * (l2_del_l + l4_val_l);

                            if !is_mono {
                                let adj_ro_l4_r = adj_s_r * g_strip;
                                let adj_ro_l2_r = adj_s_l2_r * g_strip;
                                for g_i in 0..3 {
                                    v4_add_assign(
                                        &mut tile_w[6 + g_i],
                                        v4_scale(input.l2_taps[f_base + 3 + g_i], adj_ro_l2_r),
                                    );
                                    v4_add_assign(
                                        &mut tile_w[9 + g_i],
                                        v4_scale(input.l4_taps[f_base + 3 + g_i], adj_ro_l4_r),
                                    );
                                    l4_adj_out[f_base + 3 + g_i] =
                                        flush_vec4(v4_scale(w_l4_r[g_i], adj_ro_l4_r));
                                    let v2 = flush_vec4(v4_scale(w_l2_r[g_i], adj_ro_l2_r));
                                    let p4 = (f_base + 3 + g_i) * 4;
                                    primary_out[p4..p4 + 4].copy_from_slice(&v2);
                                }
                                let l4_val_r = dot12_fixed_tree(
                                    input.l4_taps[f_base + 3],
                                    input.l4_taps[f_base + 4],
                                    input.l4_taps[f_base + 5],
                                    w_l4_r[0],
                                    w_l4_r[1],
                                    w_l4_r[2],
                                );
                                let l2_del_r = if m_core >= l2_delay {
                                    let f2 =
                                        (ss_idx * num_core + (m_core - l2_delay)) * taps_stride;
                                    dot12_fixed_tree(
                                        input.l2_taps[f2 + 3],
                                        input.l2_taps[f2 + 4],
                                        input.l2_taps[f2 + 5],
                                        w_l2_r[0],
                                        w_l2_r[1],
                                        w_l2_r[2],
                                    )
                                } else {
                                    0.0
                                };
                                tile_w[12][0] += adj_s_r * (l2_del_r + l4_val_r);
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
                l4_adj_out,
                weight_grads,
            })
        }
        READOUT_DIR_ASSEMBLE_PHI => {
            let feat_dim = u.feature_dim as usize;
            let min_dim = num_strips * 24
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
                    for feat_k in 0..24 {
                        let is_l2 = feat_k < 12;
                        let local_k = if is_l2 { feat_k } else { feat_k - 12 };
                        let tap_group = local_k >> 2;
                        let lane = local_k & 3;
                        for m_core in 0..num_core {
                            if is_l2 {
                                if m_core < l2_delay {
                                    col_l[m_core] = 0.0;
                                    col_r[m_core] = 0.0;
                                } else {
                                    let fb =
                                        (ss_idx * num_core + (m_core - l2_delay)) * taps_stride;
                                    col_l[m_core] = flush_zero(input.l2_taps[fb + tap_group][lane]);
                                    col_r[m_core] = if is_mono {
                                        0.0
                                    } else {
                                        flush_zero(input.l2_taps[fb + 3 + tap_group][lane])
                                    };
                                }
                            } else {
                                let fb = (ss_idx * num_core + m_core) * taps_stride;
                                col_l[m_core] = flush_zero(input.l4_taps[fb + tap_group][lane]);
                                col_r[m_core] = if is_mono {
                                    0.0
                                } else {
                                    flush_zero(input.l4_taps[fb + 3 + tap_group][lane])
                                };
                            }
                        }
                        let col = strip_idx * 24 + feat_k;
                        for out_f in 0..num_out {
                            let m0 = if is_decim { out_f << 1 } else { out_f };
                            primary_out[stem_phi_base + col * num_out + out_f] =
                                eval_hb_decimate(&col_l, m0, filter);
                            if !is_mono {
                                primary_out[stem_phi_base + (feat_dim + col) * num_out + out_f] =
                                    eval_hb_decimate(&col_r, m0, filter);
                            }
                        }
                    }
                }
                if include_dry {
                    let col_base = num_strips * 24;
                    for m_core in 0..num_core {
                        let d = load_v4(input.dry_or_upstream_adj, stem_idx * num_core + m_core);
                        col_l[m_core] = flush_zero(d[0]);
                        col_r[m_core] = if is_mono { 0.0 } else { flush_zero(d[1]) };
                    }
                    for out_f in 0..num_out {
                        let m0 = if is_decim { out_f << 1 } else { out_f };
                        let dl = eval_hb_decimate(&col_l, m0, filter);
                        primary_out[stem_phi_base + col_base * num_out + out_f] = dl;
                        if !is_mono {
                            let dr = eval_hb_decimate(&col_r, m0, filter);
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
                l4_adj_out: Vec::new(),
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
    use crate::gpu::abi::ReadoutDownsampleUniforms;

    #[test]
    fn test_readout_cpu_fwd_adj_inner_product_and_validation() {
        let num_core = 128_usize;
        let num_out = 64_usize;
        let mut l2 = vec![[0.0_f32; 4]; num_core * 6];
        let mut l4 = vec![[0.0_f32; 4]; num_core * 6];
        for (i, v) in l2.iter_mut().enumerate() {
            let t = i as f32 * 0.07;
            *v = [t.sin(), t.cos(), (0.5 * t).sin(), -(0.3 * t).cos()];
        }
        for (i, v) in l4.iter_mut().enumerate() {
            let t = i as f32 * 0.11;
            *v = [t.cos(), -t.sin(), (0.7 * t).cos(), (0.4 * t).sin()];
        }
        let mut params = [[0.0_f32; 4]; READOUT_PARAMS_VEC4_STRIDE];
        for (s, dst) in params.iter_mut().take(12).enumerate() {
            *dst = [0.2 + 0.03 * s as f32, -0.15, 0.12, -0.08];
        }
        params[12] = [0.85, 0.0, 0.0, 0.0];
        let up: Vec<[f32; 4]> = (0..num_out)
            .map(|n| [(n as f32 * 0.13).sin(), (n as f32 * 0.19).cos(), 0.0, 0.0])
            .collect();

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
                    mode_flags: 0,
                    feature_dim: 24,
                },
                l2_taps: &l2,
                l4_taps: &l4,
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
                    mode_flags: 0,
                    feature_dim: 24,
                },
                l2_taps: &l2,
                l4_taps: &l4,
                readout_params: &params,
                dry_or_upstream_adj: &up,
            })
            .unwrap();
            let lhs: f64 = (0..num_out)
                .map(|n| {
                    f64::from(fwd.primary_out[2 * n]) * f64::from(up[n][0])
                        + f64::from(fwd.primary_out[2 * n + 1]) * f64::from(up[n][1])
                })
                .sum();
            let mut rhs = 0.0_f64;
            for i in 0..l2.len() {
                for lane in 0..4 {
                    rhs += f64::from(l2[i][lane]) * f64::from(adj.primary_out[i * 4 + lane])
                        + f64::from(l4[i][lane]) * f64::from(adj.l4_adj_out[i][lane]);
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
                    feature_dim: 24,
                },
                l2_taps: &[],
                l4_taps: &[],
                readout_params: &[],
                dry_or_upstream_adj: &[],
            })
            .is_err()
        );

        // Cover MONO_4LANE, BYPASS_1X, ASSEMBLE_PHI with/without dry, and all validation guards.
        let l2_mo = vec![[0.1_f32; 4]; num_core * 3];
        let l4_mo = vec![[0.2_f32; 4]; num_core * 3];
        let dry_in = vec![[0.3_f32, -0.2, 0.0, 0.0]; num_core];
        let u_base = ReadoutDownsampleUniforms {
            num_core_frames: num_core as u32,
            num_out_frames: num_core as u32,
            num_strips: 1,
            num_stems: 1,
            dir_mode: READOUT_DIR_CONTRACT_DOWNSAMPLE_FWD,
            filter_mode: READOUT_FILTER_BYPASS_1X,
            mode_flags: READOUT_FLAG_MONO_4LANE,
            feature_dim: 25,
        };
        let mo_fwd = run_readout_downsample_cpu(&ReadoutDownsampleInput {
            uniforms: u_base,
            l2_taps: &l2_mo,
            l4_taps: &l4_mo,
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
            readout_params: &params,
            dry_or_upstream_adj: &dry_in,
        })
        .unwrap();
        assert_eq!(mo_adj.l4_adj_out.len(), num_core * 3);
        let mo_phi = run_readout_downsample_cpu(&ReadoutDownsampleInput {
            uniforms: ReadoutDownsampleUniforms {
                dir_mode: READOUT_DIR_ASSEMBLE_PHI,
                mode_flags: READOUT_FLAG_MONO_4LANE | READOUT_FLAG_INCLUDE_DRY_G_DI,
                ..u_base
            },
            l2_taps: &l2_mo,
            l4_taps: &l4_mo,
            readout_params: &[],
            dry_or_upstream_adj: &dry_in,
        })
        .unwrap();
        assert_eq!(mo_phi.primary_out.len(), 25 * num_core);
        let st_phi = run_readout_downsample_cpu(&ReadoutDownsampleInput {
            uniforms: ReadoutDownsampleUniforms {
                dir_mode: READOUT_DIR_ASSEMBLE_PHI,
                mode_flags: READOUT_FLAG_INCLUDE_DRY_G_DI,
                feature_dim: 26,
                ..u_base
            },
            l2_taps: &l2,
            l4_taps: &l4,
            readout_params: &[],
            dry_or_upstream_adj: &dry_in,
        })
        .unwrap();
        assert_eq!(st_phi.primary_out.len(), 2 * 26 * num_core);

        assert!(
            run_readout_downsample_cpu(&ReadoutDownsampleInput {
                uniforms: u_base,
                l2_taps: &l2_mo[..2],
                l4_taps: &l4_mo,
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
                    feature_dim: 24,
                    ..u_base
                },
                l2_taps: &l2,
                l4_taps: &l4,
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
                readout_params: &params,
                dry_or_upstream_adj: &[],
            })
            .is_err()
        );
    }
}
