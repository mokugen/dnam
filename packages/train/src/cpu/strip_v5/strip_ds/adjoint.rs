//! Reverse-mode 3-pass adjoint CPU reference for `strip_ds_adj_256` (`ADR-0030`,
//! `ref[train.pipeline.webgpu-scans-and-ozaki]`).

use dnam_kernels::{
    DYN_D_SAFETY_RAIL, MAX_ALG_R, MAX_DYN_D_CARRIER, SHAPE_S_SAFETY_RAIL,
    eval_alg_adaa1_backward_f32, eval_alg_adaa1_f32, eval_c2_wf_odd_val_and_deriv_f32,
    scrub_clamped_alg_endpoint_f32, soft_rect_quartic_f32,
};

use super::{
    DsLane, DsParams, eval_asym_paralru_step_cpu, eval_dyn_d_out, eval_play_hyst_step_cpu,
    eval_shape_s_nonlin, eval_vca_val_and_derivs, smooth_full_wave_val_and_deriv,
};
use crate::cpu::strip_v5::{clamp_f32_fallback, flush_vec4, flush_zero, load_v4};
use crate::error::TrainError;
use crate::gpu::abi::{
    DS_CKPT_VEC4_STRIDE, DS_PARAMS_VEC4_STRIDE, MAX_HIER_TILES, STRIP_DS_FLAG_HAS_P_CARRIER,
    STRIP_DS_FLAG_MASTER_4X, STRIP_DS_FLAG_MONO_4LANE, TILE_FRAMES, ds_param_slots,
};
use crate::runner::types::{StripDsAdjInput, StripDsAdjOutput};

#[derive(Clone, Copy)]
struct DsChannelGrads {
    theta_lin: f32,
    c_knee: f32,
    l_scale: f32,
    slope: f32,
    b_makeup: f32,
    w_p: f32,
    b_dyn: f32,
    drive: f32,
    g_even: f32,
    wf_mix: f32,
    lin_mix: f32,
    hyst_rho: f32,
    hyst_eta: f32,
}

fn add_channel_ds_grads(
    tile_grads: &mut [[f32; 4]; DS_PARAMS_VEC4_STRIDE],
    lane: usize,
    g: &DsChannelGrads,
) {
    tile_grads[ds_param_slots::VCA_THETA_LIN][lane] += g.theta_lin;
    tile_grads[ds_param_slots::VCA_C_KNEE][lane] += g.c_knee;
    tile_grads[ds_param_slots::VCA_L_SCALE][lane] += g.l_scale;
    tile_grads[ds_param_slots::VCA_SLOPE][lane] += g.slope;
    tile_grads[ds_param_slots::VCA_B_MAKEUP][lane] += g.b_makeup;
    tile_grads[ds_param_slots::W_P][lane] += g.w_p;
    tile_grads[ds_param_slots::B_DYN][lane] += g.b_dyn;
    tile_grads[ds_param_slots::S_DRIVE][lane] += g.drive;
    tile_grads[ds_param_slots::S_G_EVEN][lane] += g.g_even;
    tile_grads[ds_param_slots::S_WF_MIX][lane] += g.wf_mix;
    tile_grads[ds_param_slots::S_LIN_MIX][lane] += g.lin_mix;
    tile_grads[ds_param_slots::S_HYST_RHO][lane] += g.hyst_rho;
    tile_grads[ds_param_slots::S_HYST_ETA][lane] += g.hyst_eta;
}

#[allow(clippy::too_many_arguments)]
fn step_ds_channel_adj(
    u_c: f32,
    p_raw: f32,
    e_val: f32,
    r_prev: f32,
    d_prev: f32,
    d_prev2: f32,
    d_val: f32,
    nl_prev: f32,
    play_prev: f32,
    play_cur: f32,
    adj_y: f32,
    adj_y_next_box2: f32,
    adj_y_next2_box2: f32,
    adj_e_local: f32,
    adj_e_carry: f32,
    adj_r_from_next: f32,
    adj_d_from_next: f32,
    adj_p_carry: f32,
    is_master4x: bool,
    has_p: bool,
    lp: &DsLane,
) -> (f32, f32, f32, f32, f32, f32, DsChannelGrads) {
    let d_c = clamp_f32_fallback(d_val, -SHAPE_S_SAFETY_RAIL, SHAPE_S_SAFETY_RAIL, 0.0);
    let d_p = clamp_f32_fallback(d_prev, -SHAPE_S_SAFETY_RAIL, SHAPE_S_SAFETY_RAIL, 0.0);
    let d_p2 = clamp_f32_fallback(d_prev2, -SHAPE_S_SAFETY_RAIL, SHAPE_S_SAFETY_RAIL, 0.0);
    let r_p = scrub_clamped_alg_endpoint_f32(r_prev);
    let r_raw_c = scrub_clamped_alg_endpoint_f32(d_c * lp.drive);
    let hyst_active = lp.hyst_rho > 0.0 && lp.hyst_eta > 0.0;
    let r_eff_raw = if hyst_active {
        lp.hyst_eta * (play_cur - r_raw_c) + r_raw_c
    } else {
        r_raw_c
    };
    let r_curr = if hyst_active {
        scrub_clamped_alg_endpoint_f32(r_eff_raw)
    } else {
        r_raw_c
    };

    let (alg_odd, alg_even, _) = eval_alg_adaa1_f32(r_p, r_curr);
    let alg_bwd = eval_alg_adaa1_backward_f32(r_p, r_curr);
    let (wf_odd, dwf_drp, dwf_drn) = eval_c2_wf_odd_val_and_deriv_f32(r_p, r_curr);
    let odd_wf = (1.0 - lp.wf_mix) * alg_odd + lp.wf_mix * wf_odd;
    let nonlin = flush_zero(odd_wf + lp.g_even * alg_even);
    let one_m_lin = 1.0 - lp.lin_mix;

    let (adj_nonlin, adj_d_prev_loc, adj_d_curr_lin, adj_lin_mix) = if is_master4x {
        let nonlin_box2 = 0.5 * (nonlin + flush_zero(nl_prev));
        let d_aligned = 0.25 * ((d_c + d_p2) + (d_p + d_p));
        let adj_nl = 0.5 * one_m_lin * (adj_y + adj_y_next_box2);
        let adj_d_lin = 0.25 * lp.lin_mix * ((adj_y + adj_y_next2_box2) + 2.0 * adj_y_next_box2);
        (adj_nl, 0.0, adj_d_lin, adj_y * (d_aligned - nonlin_box2))
    } else {
        let d_aligned = 0.5 * (d_c + d_p);
        let half_lin = 0.5 * adj_y * lp.lin_mix;
        (
            adj_y * one_m_lin,
            half_lin,
            half_lin,
            adj_y * (d_aligned - nonlin),
        )
    };

    let adj_g_even = adj_nonlin * alg_even;
    let adj_wf_mix = adj_nonlin * (wf_odd - alg_odd);
    let adj_alg_odd = adj_nonlin * (1.0 - lp.wf_mix);
    let adj_wf_odd = adj_nonlin * lp.wf_mix;
    let adj_alg_even = adj_nonlin * lp.g_even;
    let adj_r_prev_loc = adj_alg_odd * alg_bwd.d_odd_dr_prev
        + adj_alg_even * alg_bwd.d_even_dr_prev
        + adj_wf_odd * dwf_drp;
    let adj_r_curr_loc = adj_alg_odd * alg_bwd.d_odd_dr_curr
        + adj_alg_even * alg_bwd.d_even_dr_curr
        + adj_wf_odd * dwf_drn;

    let adj_r_eff_tot = adj_r_curr_loc + adj_r_from_next;
    let (adj_r_tot, next_play_carry, adj_hyst_rho, adj_hyst_eta) = if hyst_active {
        let adj_re_in = if r_eff_raw.abs() < MAX_ALG_R {
            adj_r_eff_tot
        } else {
            0.0
        };
        let adj_eta = adj_re_in * (play_cur - r_raw_c);
        let adj_p_tot = adj_re_in * lp.hyst_eta + adj_p_carry;
        let adj_r_dir = adj_re_in * (1.0 - lp.hyst_eta);
        let p_prev_c = scrub_clamped_alg_endpoint_f32(play_prev);
        let diff = r_raw_c - flush_zero(lp.alpha_demag * p_prev_c);
        if diff.abs() < lp.hyst_rho {
            (
                adj_r_dir,
                flush_zero(lp.alpha_demag * adj_p_tot),
                0.0,
                adj_eta,
            )
        } else {
            let d_rho = if diff > 0.0 { -adj_p_tot } else { adj_p_tot };
            (adj_r_dir + adj_p_tot, 0.0, d_rho, adj_eta)
        }
    } else {
        (adj_r_eff_tot, 0.0, 0.0, 0.0)
    };

    let r_raw = d_c * lp.drive;
    let adj_r_raw = if r_raw.abs() < MAX_ALG_R {
        adj_r_tot
    } else {
        0.0
    };
    let adj_d_c = adj_d_curr_lin + adj_d_from_next + adj_r_raw * lp.drive;
    let adj_d = if d_val.abs() < SHAPE_S_SAFETY_RAIL {
        adj_d_c
    } else {
        0.0
    };
    let adj_drive = adj_r_raw * d_c;

    let vca = eval_vca_val_and_derivs(e_val, lp);
    let p_c = clamp_f32_fallback(p_raw, -MAX_DYN_D_CARRIER, MAX_DYN_D_CARRIER, 0.0);
    let am = 1.0 + lp.w_p * p_c;
    let adj_g = adj_d * am * u_c;
    let adj_u_dir = adj_d * vca.g * am;
    let adj_p = if has_p {
        adj_d * vca.g * u_c * lp.w_p
    } else {
        0.0
    };
    let adj_w_p = if has_p {
        adj_d * vca.g * u_c * p_c
    } else {
        0.0
    };
    let adj_b_dyn = adj_d * e_val;
    let adj_e_tot = adj_e_local + adj_d * lp.b_dyn + adj_g * vca.dg_de;
    let lam = adj_e_tot + adj_e_carry;

    (
        lam,
        adj_r_prev_loc,
        adj_d_prev_loc,
        next_play_carry,
        adj_u_dir,
        adj_p,
        DsChannelGrads {
            theta_lin: adj_g * vca.dg_dtheta,
            c_knee: adj_g * vca.dg_dcknee,
            l_scale: adj_g * vca.dg_dlscale,
            slope: adj_g * vca.dg_dslope,
            b_makeup: adj_g * vca.dg_dbmakeup,
            w_p: adj_w_p,
            b_dyn: adj_b_dyn,
            drive: adj_drive,
            g_even: adj_g_even,
            wf_mix: adj_wf_mix,
            lin_mix: adj_lin_mix,
            hyst_rho: adj_hyst_rho,
            hyst_eta: adj_hyst_eta,
        },
    )
}

/// Evaluates 3-pass `strip_ds_adj_256` deterministically on CPU matching the WGSL kernel.
pub fn run_strip_ds_adj_cpu(input: &StripDsAdjInput<'_>) -> Result<StripDsAdjOutput, TrainError> {
    let u = &input.uniforms;
    let num_frames = u.num_frames as usize;
    let num_strips = u.num_strips as usize;
    let num_stems = u.num_stems as usize;
    let num_tiles = (u.num_tiles as usize).max(num_frames.div_ceil(TILE_FRAMES));
    if num_frames == 0 || num_strips == 0 || num_stems == 0 || num_tiles > MAX_HIER_TILES {
        return Err(TrainError::InvalidDimensions {
            context: "strip_ds_adj_256",
            expected: MAX_HIER_TILES,
            actual: num_tiles,
        });
    }
    let total_ss = num_stems * num_strips;
    let is_mono = (u.mode_flags & STRIP_DS_FLAG_MONO_4LANE) != 0;
    let is_master4x = (u.mode_flags & STRIP_DS_FLAG_MASTER_4X) != 0;
    let has_p = (u.mode_flags & STRIP_DS_FLAG_HAS_P_CARRIER) != 0;
    let ch_stride = if is_mono { 1_usize } else { 2_usize };
    let total_frames = total_ss * num_frames;
    let e_adj_off = total_frames * ch_stride;
    let down_len = total_frames * ch_stride * if has_p { 2 } else { 1 };
    let mut downstream_adjs = vec![[0.0_f32; 4]; down_len];
    let mut param_grads = vec![[0.0_f32; 4]; total_ss * num_tiles * DS_PARAMS_VEC4_STRIDE];
    let mut entry_boundary_adjs = vec![[0.0_f32; 4]; total_ss * 6];

    for ss_idx in 0..total_ss {
        let params = DsParams::load(input.cell_params, ss_idx * DS_PARAMS_VEC4_STRIDE);
        let ckpt_ss_base = ss_idx * (num_tiles + 1) * DS_CKPT_VEC4_STRIDE;

        let mut e_prev = [
            vec![[0.0_f32; 4]; num_frames],
            vec![[0.0_f32; 4]; num_frames],
        ];
        let mut e_cur = [
            vec![[0.0_f32; 4]; num_frames],
            vec![[0.0_f32; 4]; num_frames],
        ];
        let mut r_prev = [
            vec![[0.0_f32; 4]; num_frames],
            vec![[0.0_f32; 4]; num_frames],
        ];
        let mut d_prev = [
            vec![[0.0_f32; 4]; num_frames],
            vec![[0.0_f32; 4]; num_frames],
        ];
        let mut d_prev2 = [
            vec![[0.0_f32; 4]; num_frames],
            vec![[0.0_f32; 4]; num_frames],
        ];
        let mut d_cur = [
            vec![[0.0_f32; 4]; num_frames],
            vec![[0.0_f32; 4]; num_frames],
        ];
        let mut nl_prev = [
            vec![[0.0_f32; 4]; num_frames],
            vec![[0.0_f32; 4]; num_frames],
        ];
        let mut play_prev = [
            vec![[0.0_f32; 4]; num_frames],
            vec![[0.0_f32; 4]; num_frames],
        ];
        let mut play_cur = [
            vec![[0.0_f32; 4]; num_frames],
            vec![[0.0_f32; 4]; num_frames],
        ];

        let mut st_e = [
            load_v4(input.tile_checkpoints, ckpt_ss_base),
            load_v4(input.tile_checkpoints, ckpt_ss_base + 1),
        ];
        let mut st_r = [
            load_v4(input.tile_checkpoints, ckpt_ss_base + 2),
            load_v4(input.tile_checkpoints, ckpt_ss_base + 3),
        ];
        let mut st_d = [
            load_v4(input.tile_checkpoints, ckpt_ss_base + 4),
            load_v4(input.tile_checkpoints, ckpt_ss_base + 5),
        ];
        let mut st_nl = [
            load_v4(input.tile_checkpoints, ckpt_ss_base + 6),
            load_v4(input.tile_checkpoints, ckpt_ss_base + 7),
        ];
        let mut st_d2 = [
            load_v4(input.tile_checkpoints, ckpt_ss_base + 8),
            load_v4(input.tile_checkpoints, ckpt_ss_base + 9),
        ];
        let mut st_play = [
            load_v4(input.tile_checkpoints, ckpt_ss_base + 10),
            load_v4(input.tile_checkpoints, ckpt_ss_base + 11),
        ];

        for frame_idx in 0..num_frames {
            let ib = (ss_idx * num_frames + frame_idx) * ch_stride;
            let u_v = [
                load_v4(input.inputs, ib),
                if is_mono {
                    [0.0; 4]
                } else {
                    load_v4(input.inputs, ib + 1)
                },
            ];
            let p_v = [
                if has_p {
                    load_v4(input.p_carrier, ib)
                } else {
                    [0.0; 4]
                },
                if has_p && !is_mono {
                    load_v4(input.p_carrier, ib + 1)
                } else {
                    [0.0; 4]
                },
            ];
            for ch in 0..2 {
                e_prev[ch][frame_idx] = st_e[ch];
                r_prev[ch][frame_idx] = st_r[ch];
                d_prev[ch][frame_idx] = st_d[ch];
                d_prev2[ch][frame_idx] = st_d2[ch];
                nl_prev[ch][frame_idx] = st_nl[ch];
                play_prev[ch][frame_idx] = st_play[ch];
            }
            for lane in 0..4 {
                let lp = params.lane(lane);
                let ul_c =
                    clamp_f32_fallback(u_v[0][lane], -DYN_D_SAFETY_RAIL, DYN_D_SAFETY_RAIL, 0.0);
                let ur_c = if is_mono {
                    0.0
                } else {
                    clamp_f32_fallback(u_v[1][lane], -DYN_D_SAFETY_RAIL, DYN_D_SAFETY_RAIL, 0.0)
                };
                let (rl, _) = smooth_full_wave_val_and_deriv(ul_c);
                let r_link = if is_mono {
                    [rl, 0.0]
                } else {
                    let (rr, _) = smooth_full_wave_val_and_deriv(ur_c);
                    let r_mid = 0.5 * (rl + rr);
                    if lp.stereo_link >= 1.0 {
                        [r_mid, r_mid]
                    } else {
                        [
                            rl + lp.stereo_link * (r_mid - rl),
                            rr + lp.stereo_link * (r_mid - rr),
                        ]
                    }
                };
                let u_ch = [ul_c, ur_c];
                let ch_cnt = if is_mono { 1 } else { 2 };
                for ch in 0..ch_cnt {
                    let drive_e = lp.beta_signed * u_ch[ch] + lp.beta_rect * r_link[ch];
                    let e_n = eval_asym_paralru_step_cpu(st_e[ch][lane], drive_e, &lp);
                    let d_v = eval_dyn_d_out(u_ch[ch], p_v[ch][lane], e_n, &lp);
                    let d_c =
                        clamp_f32_fallback(d_v, -SHAPE_S_SAFETY_RAIL, SHAPE_S_SAFETY_RAIL, 0.0);
                    let r_raw = scrub_clamped_alg_endpoint_f32(d_c * lp.drive);
                    let (p_n, r_c) = eval_play_hyst_step_cpu(r_raw, st_play[ch][lane], &lp);
                    let nl_c = if is_master4x {
                        eval_shape_s_nonlin(
                            scrub_clamped_alg_endpoint_f32(st_r[ch][lane]),
                            r_c,
                            &lp,
                        )
                    } else {
                        0.0
                    };
                    e_cur[ch][frame_idx][lane] = e_n;
                    d_cur[ch][frame_idx][lane] = d_v;
                    play_cur[ch][frame_idx][lane] = p_n;
                    st_e[ch][lane] = e_n;
                    st_r[ch][lane] = r_c;
                    st_play[ch][lane] = p_n;
                    st_d2[ch][lane] = clamp_f32_fallback(
                        st_d[ch][lane],
                        -SHAPE_S_SAFETY_RAIL,
                        SHAPE_S_SAFETY_RAIL,
                        0.0,
                    );
                    st_d[ch][lane] = d_c;
                    st_nl[ch][lane] = nl_c;
                }
            }
        }

        let mut carry_e = [[0.0_f32; 4]; 2];
        let mut carry_r = [[0.0_f32; 4]; 2];
        let mut carry_d = [[0.0_f32; 4]; 2];
        let mut carry_p = [[0.0_f32; 4]; 2];
        if let Some(exit) = input.exit_boundary_adjs {
            let eb = ss_idx * 6;
            carry_e[0] = load_v4(exit, eb);
            carry_r[0] = load_v4(exit, eb + 2);
            carry_d[0] = load_v4(exit, eb + 4);
            if !is_mono {
                carry_e[1] = load_v4(exit, eb + 1);
                carry_r[1] = load_v4(exit, eb + 3);
                carry_d[1] = load_v4(exit, eb + 5);
            }
        }

        for tile_idx in (0..num_tiles).rev() {
            let f0 = tile_idx * TILE_FRAMES;
            let f1 = (f0 + TILE_FRAMES).min(num_frames);
            let mut tile_grads = [[0.0_f32; 4]; DS_PARAMS_VEC4_STRIDE];

            for frame_idx in (f0..f1).rev() {
                let ss_f = ss_idx * num_frames + frame_idx;
                let ib = ss_f * ch_stride;
                let u_l_v = load_v4(input.inputs, ib);
                let u_r_v = if is_mono {
                    [0.0; 4]
                } else {
                    load_v4(input.inputs, ib + 1)
                };
                let p_l_v = if has_p {
                    load_v4(input.p_carrier, ib)
                } else {
                    [0.0; 4]
                };
                let p_r_v = if has_p && !is_mono {
                    load_v4(input.p_carrier, ib + 1)
                } else {
                    [0.0; 4]
                };
                let adj_y_l = load_v4(input.upstream_adjs, ib);
                let adj_y_r = if is_mono {
                    [0.0; 4]
                } else {
                    load_v4(input.upstream_adjs, ib + 1)
                };
                let (adj_yn_l, adj_yn_r) = if is_master4x && frame_idx + 1 < num_frames {
                    let ib2 = (ss_f + 1) * ch_stride;
                    (
                        load_v4(input.upstream_adjs, ib2),
                        if is_mono {
                            [0.0; 4]
                        } else {
                            load_v4(input.upstream_adjs, ib2 + 1)
                        },
                    )
                } else {
                    ([0.0; 4], [0.0; 4])
                };
                let (adj_yn2_l, adj_yn2_r) = if is_master4x && frame_idx + 2 < num_frames {
                    let ib3 = (ss_f + 2) * ch_stride;
                    (
                        load_v4(input.upstream_adjs, ib3),
                        if is_mono {
                            [0.0; 4]
                        } else {
                            load_v4(input.upstream_adjs, ib3 + 1)
                        },
                    )
                } else {
                    ([0.0; 4], [0.0; 4])
                };
                let adj_eloc_l = load_v4(input.upstream_adjs, e_adj_off + ib);
                let adj_eloc_r = if is_mono {
                    [0.0; 4]
                } else {
                    load_v4(input.upstream_adjs, e_adj_off + ib + 1)
                };

                let mut adj_u_l = [0.0_f32; 4];
                let mut adj_u_r = [0.0_f32; 4];
                let mut adj_p_l = [0.0_f32; 4];
                let mut adj_p_r = [0.0_f32; 4];

                for lane in 0..4 {
                    let lp = params.lane(lane);
                    let ul_c =
                        clamp_f32_fallback(u_l_v[lane], -DYN_D_SAFETY_RAIL, DYN_D_SAFETY_RAIL, 0.0);
                    let ur_c = if is_mono {
                        0.0
                    } else {
                        clamp_f32_fallback(u_r_v[lane], -DYN_D_SAFETY_RAIL, DYN_D_SAFETY_RAIL, 0.0)
                    };
                    let (rl, drl_du) = smooth_full_wave_val_and_deriv(ul_c);
                    let (rr, drr_du) = if is_mono {
                        (0.0, 0.0)
                    } else {
                        smooth_full_wave_val_and_deriv(ur_c)
                    };
                    let r_mid = 0.5 * (rl + rr);
                    let (r_link_l, r_link_r) = if is_mono {
                        (rl, 0.0)
                    } else if lp.stereo_link >= 1.0 {
                        (r_mid, r_mid)
                    } else {
                        (
                            rl + lp.stereo_link * (r_mid - rl),
                            rr + lp.stereo_link * (r_mid - rr),
                        )
                    };

                    let (lam_l, nrl, ndl, npl, aud_l, ap_l, g_l) = step_ds_channel_adj(
                        ul_c,
                        p_l_v[lane],
                        e_cur[0][frame_idx][lane],
                        r_prev[0][frame_idx][lane],
                        d_prev[0][frame_idx][lane],
                        d_prev2[0][frame_idx][lane],
                        d_cur[0][frame_idx][lane],
                        nl_prev[0][frame_idx][lane],
                        play_prev[0][frame_idx][lane],
                        play_cur[0][frame_idx][lane],
                        adj_y_l[lane],
                        adj_yn_l[lane],
                        adj_yn2_l[lane],
                        adj_eloc_l[lane],
                        carry_e[0][lane],
                        carry_r[0][lane],
                        carry_d[0][lane],
                        carry_p[0][lane],
                        is_master4x,
                        has_p,
                        &lp,
                    );
                    let one_m_a = 1.0 - lp.alpha;
                    let drive_l = lp.beta_signed * ul_c + lp.beta_rect * r_link_l;
                    let ep_l = flush_zero(e_prev[0][frame_idx][lane]);
                    let (phi_l, dphi_l) = soft_rect_quartic_f32(drive_l - ep_l);
                    carry_e[0][lane] = flush_zero((lp.alpha - lp.delta_alpha * dphi_l) * lam_l);
                    carry_r[0][lane] = flush_zero(nrl);
                    carry_d[0][lane] = flush_zero(ndl);
                    carry_p[0][lane] = flush_zero(npl);

                    let adj_drive_l = lam_l * (one_m_a + lp.delta_alpha * dphi_l);
                    if is_mono {
                        let adj_rl = adj_drive_l * lp.beta_rect;
                        adj_u_l[lane] =
                            flush_zero(aud_l + adj_drive_l * lp.beta_signed + adj_rl * drl_du);
                        adj_p_l[lane] = flush_zero(ap_l);
                        tile_grads[ds_param_slots::ALPHA][lane] += lam_l * (ep_l - drive_l);
                        tile_grads[ds_param_slots::DELTA_ALPHA][lane] += lam_l * phi_l;
                        tile_grads[ds_param_slots::BETA_SIGNED][lane] += adj_drive_l * ul_c;
                        tile_grads[ds_param_slots::BETA_RECT][lane] += adj_drive_l * r_link_l;
                        add_channel_ds_grads(&mut tile_grads, lane, &g_l);
                    } else {
                        let (lam_r, nrr, ndr, npr, aud_r, ap_r, g_r) = step_ds_channel_adj(
                            ur_c,
                            p_r_v[lane],
                            e_cur[1][frame_idx][lane],
                            r_prev[1][frame_idx][lane],
                            d_prev[1][frame_idx][lane],
                            d_prev2[1][frame_idx][lane],
                            d_cur[1][frame_idx][lane],
                            nl_prev[1][frame_idx][lane],
                            play_prev[1][frame_idx][lane],
                            play_cur[1][frame_idx][lane],
                            adj_y_r[lane],
                            adj_yn_r[lane],
                            adj_yn2_r[lane],
                            adj_eloc_r[lane],
                            carry_e[1][lane],
                            carry_r[1][lane],
                            carry_d[1][lane],
                            carry_p[1][lane],
                            is_master4x,
                            has_p,
                            &lp,
                        );
                        let drive_r = lp.beta_signed * ur_c + lp.beta_rect * r_link_r;
                        let ep_r = flush_zero(e_prev[1][frame_idx][lane]);
                        let (phi_r, dphi_r) = soft_rect_quartic_f32(drive_r - ep_r);
                        carry_e[1][lane] = flush_zero((lp.alpha - lp.delta_alpha * dphi_r) * lam_r);
                        carry_r[1][lane] = flush_zero(nrr);
                        carry_d[1][lane] = flush_zero(ndr);
                        carry_p[1][lane] = flush_zero(npr);

                        let adj_drive_r = lam_r * (one_m_a + lp.delta_alpha * dphi_r);
                        let adj_rlink_l = adj_drive_l * lp.beta_rect;
                        let adj_rlink_r = adj_drive_r * lp.beta_rect;
                        let half_link = 0.5 * lp.stereo_link;
                        let diag_link = 1.0 - half_link;
                        let adj_rl = diag_link * adj_rlink_l + half_link * adj_rlink_r;
                        let adj_rr = half_link * adj_rlink_l + diag_link * adj_rlink_r;

                        adj_u_l[lane] =
                            flush_zero(aud_l + adj_drive_l * lp.beta_signed + adj_rl * drl_du);
                        adj_u_r[lane] =
                            flush_zero(aud_r + adj_drive_r * lp.beta_signed + adj_rr * drr_du);
                        adj_p_l[lane] = flush_zero(ap_l);
                        adj_p_r[lane] = flush_zero(ap_r);

                        tile_grads[ds_param_slots::ALPHA][lane] +=
                            lam_l * (ep_l - drive_l) + lam_r * (ep_r - drive_r);
                        tile_grads[ds_param_slots::DELTA_ALPHA][lane] +=
                            lam_l * phi_l + lam_r * phi_r;
                        tile_grads[ds_param_slots::BETA_SIGNED][lane] +=
                            adj_drive_l * ul_c + adj_drive_r * ur_c;
                        tile_grads[ds_param_slots::BETA_RECT][lane] +=
                            adj_drive_l * r_link_l + adj_drive_r * r_link_r;
                        tile_grads[ds_param_slots::STEREO_LINK][lane] +=
                            adj_rlink_l * (r_mid - rl) + adj_rlink_r * (r_mid - rr);
                        add_channel_ds_grads(&mut tile_grads, lane, &g_l);
                        add_channel_ds_grads(&mut tile_grads, lane, &g_r);
                    }
                }

                downstream_adjs[ib] = adj_u_l;
                if !is_mono {
                    downstream_adjs[ib + 1] = adj_u_r;
                }
                if has_p {
                    let p_off = total_frames * ch_stride;
                    downstream_adjs[p_off + ib] = adj_p_l;
                    if !is_mono {
                        downstream_adjs[p_off + ib + 1] = adj_p_r;
                    }
                }
            }

            let gb = (ss_idx * num_tiles + tile_idx) * DS_PARAMS_VEC4_STRIDE;
            for slot in 0..DS_PARAMS_VEC4_STRIDE {
                param_grads[gb + slot] = flush_vec4(tile_grads[slot]);
            }
        }

        let eb = ss_idx * 6;
        entry_boundary_adjs[eb] = carry_e[0];
        entry_boundary_adjs[eb + 1] = carry_e[1];
        entry_boundary_adjs[eb + 2] = carry_r[0];
        entry_boundary_adjs[eb + 3] = carry_r[1];
        entry_boundary_adjs[eb + 4] = carry_d[0];
        entry_boundary_adjs[eb + 5] = carry_d[1];
    }

    Ok(StripDsAdjOutput {
        downstream_adjs,
        param_grads,
        entry_boundary_adjs,
    })
}
