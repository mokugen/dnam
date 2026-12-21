//! Deterministic CPU reference implementation of `strip_ds_fwd_256` and 3-pass `strip_ds_adj_256`
//! (Atom `D` signed-flux/rectified envelope + vertical `stereo_link` + `UnifiedLogKneeVca` +
//! `P -> D` AM + `b_dyn * e`, fused with Atom `S` `AlgADAA1(4096, NR3)` + $C^2$ wavefolder +
//! zero-DC `g_even` + delay-matched `lin_mix` for `1x/2x` and `Master 4x`; `ADR-0030`,
//! `ref[train.pipeline.webgpu-scans-and-ozaki]`).

mod adjoint;

pub use adjoint::run_strip_ds_adj_cpu;

use dnam_kernels::{
    DYN_D_SAFETY_RAIL, FAST_LOG2_CEIL, FAST_LOG2_FLOOR, IEEE754_F32_EXP_ALL_ONES,
    IEEE754_F32_EXP_BIAS, IEEE754_F32_EXP_MASK, IEEE754_F32_MANTISSA_BITS,
    IEEE754_F32_MANTISSA_MASK, IEEE754_F32_ONE_BITS, LOG_VCA_MAX_C_KNEE, LOG_VCA_MAX_ENV,
    LOG_VCA_MAX_OCT, LOG_VCA_MIN_C_KNEE, LOG_VCA_MIN_OCT, MAX_DYN_D_B_DYN, MAX_DYN_D_BETA,
    MAX_DYN_D_CARRIER, MAX_DYN_D_W_P, MAX_PARALRU_R_F32, MAX_SHAPE_S_DRIVE, MAX_SHAPE_S_G_EVEN,
    MAX_SHAPE_S_HYST_ETA, MAX_SHAPE_S_HYST_RHO, SHAPE_S_SAFETY_RAIL, const_f32_pow2,
    eval_alg_adaa1_f32, eval_c2_wf_odd_val_and_deriv_f32, exp2_clamped5_f32,
    scrub_clamped_alg_endpoint_f32, soft_rect_quartic_f32,
};

use super::{clamp_f32_fallback, flush_vec4, flush_zero, load_v4};
use crate::error::TrainError;
use crate::gpu::abi::{
    DS_CKPT_VEC4_STRIDE, DS_PARAMS_VEC4_STRIDE, STRIP_DS_FLAG_HAS_P_CARRIER,
    STRIP_DS_FLAG_MASTER_4X, STRIP_DS_FLAG_MONO_4LANE, TILE_FRAMES, ds_param_slots,
};
use crate::runner::types::{StripDsFwdInput, StripDsFwdOutput};

const LOG2_A0: f32 = 0.440_780_8;
const LOG2_A1: f32 = -0.242_669_46;
const LOG2_A2: f32 = 0.081_615_74;

#[derive(Clone, Copy)]
pub(super) struct DsParams {
    pub alpha: [f32; 4],
    pub delta_alpha: [f32; 4],
    pub beta_signed: [f32; 4],
    pub beta_rect: [f32; 4],
    pub stereo_link: [f32; 4],
    pub theta_lin: [f32; 4],
    pub c_knee: [f32; 4],
    pub l_scale: [f32; 4],
    pub slope: [f32; 4],
    pub b_makeup: [f32; 4],
    pub w_p: [f32; 4],
    pub b_dyn: [f32; 4],
    pub drive: [f32; 4],
    pub g_even: [f32; 4],
    pub wf_mix: [f32; 4],
    pub lin_mix: [f32; 4],
    pub hyst_rho: [f32; 4],
    pub hyst_eta: [f32; 4],
    pub alpha_demag: [f32; 4],
}

#[derive(Clone, Copy)]
pub(super) struct DsLane {
    pub alpha: f32,
    pub delta_alpha: f32,
    pub beta_signed: f32,
    pub beta_rect: f32,
    pub stereo_link: f32,
    pub theta_lin: f32,
    pub c_knee: f32,
    pub l_scale: f32,
    pub slope: f32,
    pub b_makeup: f32,
    pub w_p: f32,
    pub b_dyn: f32,
    pub drive: f32,
    pub g_even: f32,
    pub wf_mix: f32,
    pub lin_mix: f32,
    pub hyst_rho: f32,
    pub hyst_eta: f32,
    pub alpha_demag: f32,
}

impl DsParams {
    pub(super) fn load(params: &[[f32; 4]], base: usize) -> Self {
        Self {
            alpha: load_v4(params, base + ds_param_slots::ALPHA),
            delta_alpha: load_v4(params, base + ds_param_slots::DELTA_ALPHA),
            beta_signed: load_v4(params, base + ds_param_slots::BETA_SIGNED),
            beta_rect: load_v4(params, base + ds_param_slots::BETA_RECT),
            stereo_link: load_v4(params, base + ds_param_slots::STEREO_LINK),
            theta_lin: load_v4(params, base + ds_param_slots::VCA_THETA_LIN),
            c_knee: load_v4(params, base + ds_param_slots::VCA_C_KNEE),
            l_scale: load_v4(params, base + ds_param_slots::VCA_L_SCALE),
            slope: load_v4(params, base + ds_param_slots::VCA_SLOPE),
            b_makeup: load_v4(params, base + ds_param_slots::VCA_B_MAKEUP),
            w_p: load_v4(params, base + ds_param_slots::W_P),
            b_dyn: load_v4(params, base + ds_param_slots::B_DYN),
            drive: load_v4(params, base + ds_param_slots::S_DRIVE),
            g_even: load_v4(params, base + ds_param_slots::S_G_EVEN),
            wf_mix: load_v4(params, base + ds_param_slots::S_WF_MIX),
            lin_mix: load_v4(params, base + ds_param_slots::S_LIN_MIX),
            hyst_rho: load_v4(params, base + ds_param_slots::S_HYST_RHO),
            hyst_eta: load_v4(params, base + ds_param_slots::S_HYST_ETA),
            alpha_demag: load_v4(params, base + ds_param_slots::S_ALPHA_DEMAG),
        }
    }

    pub(super) fn lane(&self, lane: usize) -> DsLane {
        let alpha = clamp_f32_fallback(self.alpha[lane], 0.0, MAX_PARALRU_R_F32, 0.0);
        DsLane {
            alpha,
            delta_alpha: clamp_f32_fallback(self.delta_alpha[lane], 0.0, alpha, 0.0),
            beta_signed: clamp_f32_fallback(
                self.beta_signed[lane],
                -MAX_DYN_D_BETA,
                MAX_DYN_D_BETA,
                0.0,
            ),
            beta_rect: clamp_f32_fallback(self.beta_rect[lane], 0.0, MAX_DYN_D_BETA, 0.0),
            stereo_link: clamp_f32_fallback(self.stereo_link[lane], 0.0, 1.0, 0.0),
            theta_lin: clamp_f32_fallback(self.theta_lin[lane], 0.0, LOG_VCA_MAX_ENV, 0.0),
            c_knee: clamp_f32_fallback(
                self.c_knee[lane],
                LOG_VCA_MIN_C_KNEE,
                LOG_VCA_MAX_C_KNEE,
                1.0,
            ),
            l_scale: clamp_f32_fallback(self.l_scale[lane], -40.0, 40.0, 0.0),
            slope: clamp_f32_fallback(self.slope[lane], -32.0, 32.0, 0.0),
            b_makeup: clamp_f32_fallback(
                self.b_makeup[lane],
                LOG_VCA_MIN_OCT,
                LOG_VCA_MAX_OCT,
                0.0,
            ),
            w_p: clamp_f32_fallback(self.w_p[lane], -MAX_DYN_D_W_P, MAX_DYN_D_W_P, 0.0),
            b_dyn: clamp_f32_fallback(self.b_dyn[lane], -MAX_DYN_D_B_DYN, MAX_DYN_D_B_DYN, 0.0),
            drive: clamp_f32_fallback(self.drive[lane], 0.0, MAX_SHAPE_S_DRIVE, 0.0),
            g_even: clamp_f32_fallback(
                self.g_even[lane],
                -MAX_SHAPE_S_G_EVEN,
                MAX_SHAPE_S_G_EVEN,
                0.0,
            ),
            wf_mix: clamp_f32_fallback(self.wf_mix[lane], 0.0, 1.0, 0.0),
            lin_mix: clamp_f32_fallback(self.lin_mix[lane], 0.0, 1.0, 0.0),
            hyst_rho: clamp_f32_fallback(self.hyst_rho[lane], 0.0, MAX_SHAPE_S_HYST_RHO, 0.0),
            hyst_eta: clamp_f32_fallback(self.hyst_eta[lane], 0.0, MAX_SHAPE_S_HYST_ETA, 0.0),
            alpha_demag: clamp_f32_fallback(self.alpha_demag[lane], 0.0, MAX_PARALRU_R_F32, 0.0),
        }
    }
}

#[inline(always)]
pub(super) fn smooth_full_wave_val_and_deriv(u: f32) -> (f32, f32) {
    let (p, dp) = soft_rect_quartic_f32(u);
    let (n, dn) = soft_rect_quartic_f32(-u);
    (flush_zero(p + n), dp - dn)
}

#[inline(always)]
fn fast_log2_val_and_deriv(x: f32) -> (f32, f32) {
    if x.is_nan() || x <= 0.0 {
        return (FAST_LOG2_FLOOR, 0.0);
    }
    if !x.is_finite() {
        return (FAST_LOG2_CEIL, 0.0);
    }
    let bits = x.to_bits();
    let (norm_bits, exp_adj) = if (bits & IEEE754_F32_EXP_MASK) == 0 {
        ((x * const_f32_pow2(24)).to_bits(), -24_i32)
    } else {
        (bits, 0_i32)
    };
    let exp_unbiased = (((norm_bits >> IEEE754_F32_MANTISSA_BITS) & IEEE754_F32_EXP_ALL_ONES)
        as i32)
        - (IEEE754_F32_EXP_BIAS as i32)
        + exp_adj;
    let mant_bits = (norm_bits & IEEE754_F32_MANTISSA_MASK) | IEEE754_F32_ONE_BITS;
    let f = f32::from_bits(mant_bits) - 1.0;
    let poly = LOG2_A0 + f * (LOG2_A1 + f * LOG2_A2);
    let dpoly = LOG2_A1 + 2.0 * LOG2_A2 * f;
    let val = (exp_unbiased as f32) + f + f * (1.0 - f) * poly;
    let dval_df = 1.0 + (1.0 - 2.0 * f) * poly + f * (1.0 - f) * dpoly;
    let inv_pow2_e = if (-126..=126).contains(&exp_unbiased) {
        f32::from_bits(((IEEE754_F32_EXP_BIAS as i32 - exp_unbiased) as u32) << 23)
    } else {
        0.0
    };
    (val, dval_df * inv_pow2_e)
}

#[derive(Clone, Copy)]
pub(super) struct VcaDerivs {
    pub g: f32,
    pub dg_de: f32,
    pub dg_dtheta: f32,
    pub dg_dcknee: f32,
    pub dg_dlscale: f32,
    pub dg_dslope: f32,
    pub dg_dbmakeup: f32,
}

pub(super) fn eval_vca_val_and_derivs(e: f32, p: &DsLane) -> VcaDerivs {
    let e_open = e > 0.0 && e < LOG_VCA_MAX_ENV;
    let e_c = clamp_f32_fallback(e, 0.0, LOG_VCA_MAX_ENV, 0.0);
    let excess_lin = e_c - p.theta_lin;
    let ex_open = excess_lin > 0.0;
    let e_excess = (if ex_open { excess_lin } else { 0.0 }) + p.c_knee;
    let (log_v, dlog_dx) = fast_log2_val_and_deriv(e_excess);
    let oct_raw = log_v - p.l_scale;
    let oct_open = oct_raw > 0.0;
    let excess_oct = if oct_open { oct_raw } else { 0.0 };
    let exp_arg_raw = p.b_makeup - p.slope * excess_oct;
    let arg_open = exp_arg_raw > LOG_VCA_MIN_OCT && exp_arg_raw < LOG_VCA_MAX_OCT;
    let exp_arg = clamp_f32_fallback(exp_arg_raw, LOG_VCA_MIN_OCT, LOG_VCA_MAX_OCT, 0.0);
    let g = exp2_clamped5_f32(exp_arg);
    if !arg_open {
        return VcaDerivs {
            g,
            dg_de: 0.0,
            dg_dtheta: 0.0,
            dg_dcknee: 0.0,
            dg_dlscale: 0.0,
            dg_dslope: 0.0,
            dg_dbmakeup: 0.0,
        };
    }
    let dg_darg = g * core::f32::consts::LN_2;
    let dg_dbmakeup = dg_darg;
    let dg_dslope = -dg_darg * excess_oct;
    if !oct_open {
        return VcaDerivs {
            g,
            dg_de: 0.0,
            dg_dtheta: 0.0,
            dg_dcknee: 0.0,
            dg_dlscale: 0.0,
            dg_dslope,
            dg_dbmakeup,
        };
    }
    let dg_doct = -dg_darg * p.slope;
    let dg_dlscale = -dg_doct;
    let dg_dexcess = dg_doct * dlog_dx;
    let dg_dcknee = dg_dexcess;
    let dg_de = if ex_open && e_open { dg_dexcess } else { 0.0 };
    let dg_dtheta = if ex_open { -dg_dexcess } else { 0.0 };
    VcaDerivs {
        g,
        dg_de,
        dg_dtheta,
        dg_dcknee,
        dg_dlscale,
        dg_dslope,
        dg_dbmakeup,
    }
}

#[inline(always)]
pub(super) fn eval_dyn_d_out(u_c: f32, p_raw: f32, e_new: f32, lp: &DsLane) -> f32 {
    let p_c = clamp_f32_fallback(p_raw, -MAX_DYN_D_CARRIER, MAX_DYN_D_CARRIER, 0.0);
    let g_vca = eval_vca_val_and_derivs(e_new, lp).g;
    let am = 1.0 + lp.w_p * p_c;
    clamp_f32_fallback(
        g_vca * am * u_c + lp.b_dyn * e_new,
        -DYN_D_SAFETY_RAIL,
        DYN_D_SAFETY_RAIL,
        0.0,
    )
}

#[inline(always)]
pub(super) fn eval_asym_paralru_step_cpu(e_prev: f32, drive_e: f32, lp: &DsLane) -> f32 {
    let ep = flush_zero(e_prev);
    let e_lin = lp.alpha * ep + (1.0 - lp.alpha) * drive_e;
    let e_raw = if lp.delta_alpha > 0.0 {
        let (phi, _) = soft_rect_quartic_f32(drive_e - ep);
        lp.delta_alpha * phi + e_lin
    } else {
        e_lin
    };
    clamp_f32_fallback(e_raw, -DYN_D_SAFETY_RAIL, DYN_D_SAFETY_RAIL, 0.0)
}

#[inline(always)]
pub(super) fn eval_play_hyst_step_cpu(r_raw: f32, play_prev: f32, lp: &DsLane) -> (f32, f32) {
    if lp.hyst_rho > 0.0 && lp.hyst_eta > 0.0 {
        let p_prev = scrub_clamped_alg_endpoint_f32(play_prev);
        let diff = r_raw - flush_zero(lp.alpha_demag * p_prev);
        let p_new = flush_zero(r_raw - diff.clamp(-lp.hyst_rho, lp.hyst_rho));
        let r_eff = scrub_clamped_alg_endpoint_f32(lp.hyst_eta * (p_new - r_raw) + r_raw);
        (p_new, r_eff)
    } else {
        (0.0, r_raw)
    }
}

#[inline(always)]
pub(super) fn eval_shape_s_nonlin(r_prev: f32, r_curr: f32, lp: &DsLane) -> f32 {
    let (alg_odd, alg_even, _) = eval_alg_adaa1_f32(r_prev, r_curr);
    let odd_wf = if lp.wf_mix > 0.0 {
        let (wf_odd, _, _) = eval_c2_wf_odd_val_and_deriv_f32(r_prev, r_curr);
        (1.0 - lp.wf_mix) * alg_odd + lp.wf_mix * wf_odd
    } else {
        alg_odd
    };
    flush_zero(odd_wf + lp.g_even * alg_even)
}

/// Evaluates `strip_ds_fwd_256` deterministically on CPU matching the WGSL kernel.
pub fn run_strip_ds_fwd_cpu(input: &StripDsFwdInput<'_>) -> Result<StripDsFwdOutput, TrainError> {
    let u = &input.uniforms;
    let num_frames = u.num_frames as usize;
    let num_strips = u.num_strips as usize;
    let num_stems = u.num_stems as usize;
    let num_tiles = (u.num_tiles as usize).max(num_frames.div_ceil(TILE_FRAMES));
    if num_frames == 0 || num_strips == 0 || num_stems == 0 {
        return Err(TrainError::InvalidDimensions {
            context: "strip_ds_fwd_256",
            expected: 1,
            actual: 0,
        });
    }
    let total_ss = num_stems * num_strips;
    let is_mono = (u.mode_flags & STRIP_DS_FLAG_MONO_4LANE) != 0;
    let is_master4x = (u.mode_flags & STRIP_DS_FLAG_MASTER_4X) != 0;
    let has_p = (u.mode_flags & STRIP_DS_FLAG_HAS_P_CARRIER) != 0;
    let ch_stride = if is_mono { 1_usize } else { 2_usize };
    let need_in = total_ss * num_frames * ch_stride;
    if input.inputs.len() < need_in || input.cell_params.len() < total_ss * DS_PARAMS_VEC4_STRIDE {
        return Err(TrainError::InvalidDimensions {
            context: "strip_ds_fwd_256(inputs/params)",
            expected: need_in,
            actual: input.inputs.len(),
        });
    }
    if has_p && input.p_carrier.len() < need_in {
        return Err(TrainError::InvalidDimensions {
            context: "strip_ds_fwd_256(p_carrier)",
            expected: need_in,
            actual: input.p_carrier.len(),
        });
    }

    let ckpt_len = total_ss * (num_tiles + 1) * DS_CKPT_VEC4_STRIDE;
    let mut tile_checkpoints = vec![[0.0_f32; 4]; ckpt_len];
    if let Some(init) = input.init_checkpoints {
        let copy_n = init.len().min(ckpt_len);
        tile_checkpoints[..copy_n].copy_from_slice(&init[..copy_n]);
    }
    let mut y_s_outputs = vec![[0.0_f32; 4]; need_in];
    let mut e_outputs = vec![[0.0_f32; 4]; need_in];

    for ss_idx in 0..total_ss {
        let params = DsParams::load(input.cell_params, ss_idx * DS_PARAMS_VEC4_STRIDE);
        let ckpt_ss_base = ss_idx * (num_tiles + 1) * DS_CKPT_VEC4_STRIDE;
        let mut st_e = [
            tile_checkpoints[ckpt_ss_base],
            tile_checkpoints[ckpt_ss_base + 1],
        ];
        let mut st_r = [
            tile_checkpoints[ckpt_ss_base + 2],
            tile_checkpoints[ckpt_ss_base + 3],
        ];
        let mut st_d = [
            tile_checkpoints[ckpt_ss_base + 4],
            tile_checkpoints[ckpt_ss_base + 5],
        ];
        let mut st_nl = [
            tile_checkpoints[ckpt_ss_base + 6],
            tile_checkpoints[ckpt_ss_base + 7],
        ];
        let mut st_d2 = [
            tile_checkpoints[ckpt_ss_base + 8],
            tile_checkpoints[ckpt_ss_base + 9],
        ];
        let mut st_play = [
            tile_checkpoints[ckpt_ss_base + 10],
            tile_checkpoints[ckpt_ss_base + 11],
        ];

        for tile_idx in 0..num_tiles {
            if tile_idx > 0 {
                let cb = ckpt_ss_base + tile_idx * DS_CKPT_VEC4_STRIDE;
                tile_checkpoints[cb] = flush_vec4(st_e[0]);
                tile_checkpoints[cb + 1] = flush_vec4(st_e[1]);
                tile_checkpoints[cb + 2] = flush_vec4(st_r[0]);
                tile_checkpoints[cb + 3] = flush_vec4(st_r[1]);
                tile_checkpoints[cb + 4] = flush_vec4(st_d[0]);
                tile_checkpoints[cb + 5] = flush_vec4(st_d[1]);
                tile_checkpoints[cb + 6] = flush_vec4(st_nl[0]);
                tile_checkpoints[cb + 7] = flush_vec4(st_nl[1]);
                tile_checkpoints[cb + 8] = flush_vec4(st_d2[0]);
                tile_checkpoints[cb + 9] = flush_vec4(st_d2[1]);
                tile_checkpoints[cb + 10] = flush_vec4(st_play[0]);
                tile_checkpoints[cb + 11] = flush_vec4(st_play[1]);
            }
            let f0 = tile_idx * TILE_FRAMES;
            let f1 = (f0 + TILE_FRAMES).min(num_frames);
            for frame_idx in f0..f1 {
                let ib = (ss_idx * num_frames + frame_idx) * ch_stride;
                let u_v = [
                    input.inputs[ib],
                    if is_mono {
                        [0.0; 4]
                    } else {
                        input.inputs[ib + 1]
                    },
                ];
                let p_v = [
                    if has_p { input.p_carrier[ib] } else { [0.0; 4] },
                    if has_p && !is_mono {
                        input.p_carrier[ib + 1]
                    } else {
                        [0.0; 4]
                    },
                ];
                let mut ys_out = [[0.0_f32; 4]; 2];
                for lane in 0..4 {
                    let lp = params.lane(lane);
                    let ul_c = clamp_f32_fallback(
                        u_v[0][lane],
                        -DYN_D_SAFETY_RAIL,
                        DYN_D_SAFETY_RAIL,
                        0.0,
                    );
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
                        let e_new = eval_asym_paralru_step_cpu(st_e[ch][lane], drive_e, &lp);
                        let d_val = eval_dyn_d_out(u_ch[ch], p_v[ch][lane], e_new, &lp);
                        let d_c = clamp_f32_fallback(
                            d_val,
                            -SHAPE_S_SAFETY_RAIL,
                            SHAPE_S_SAFETY_RAIL,
                            0.0,
                        );
                        let r_raw = scrub_clamped_alg_endpoint_f32(d_c * lp.drive);
                        let (play_new, r_curr) =
                            eval_play_hyst_step_cpu(r_raw, st_play[ch][lane], &lp);
                        let d_prev = clamp_f32_fallback(
                            st_d[ch][lane],
                            -SHAPE_S_SAFETY_RAIL,
                            SHAPE_S_SAFETY_RAIL,
                            0.0,
                        );
                        let d_prev2 = clamp_f32_fallback(
                            st_d2[ch][lane],
                            -SHAPE_S_SAFETY_RAIL,
                            SHAPE_S_SAFETY_RAIL,
                            0.0,
                        );
                        let r_prev = scrub_clamped_alg_endpoint_f32(st_r[ch][lane]);
                        let nonlin = eval_shape_s_nonlin(r_prev, r_curr, &lp);
                        if is_master4x {
                            let box2 = 0.5 * (nonlin + flush_zero(st_nl[ch][lane]));
                            let d_aligned = 0.25 * ((d_c + d_prev2) + (d_prev + d_prev));
                            ys_out[ch][lane] =
                                flush_zero((1.0 - lp.lin_mix) * box2 + lp.lin_mix * d_aligned);
                            st_nl[ch][lane] = nonlin;
                        } else {
                            let d_aligned = 0.5 * (d_c + d_prev);
                            ys_out[ch][lane] =
                                flush_zero((1.0 - lp.lin_mix) * nonlin + lp.lin_mix * d_aligned);
                            st_nl[ch][lane] = 0.0;
                        }
                        st_e[ch][lane] = e_new;
                        st_r[ch][lane] = r_curr;
                        st_play[ch][lane] = play_new;
                        st_d2[ch][lane] = d_prev;
                        st_d[ch][lane] = d_c;
                    }
                }
                y_s_outputs[ib] = ys_out[0];
                e_outputs[ib] = st_e[0];
                if !is_mono {
                    y_s_outputs[ib + 1] = ys_out[1];
                    e_outputs[ib + 1] = st_e[1];
                }
            }
        }

        let ce = ckpt_ss_base + num_tiles * DS_CKPT_VEC4_STRIDE;
        tile_checkpoints[ce] = flush_vec4(st_e[0]);
        tile_checkpoints[ce + 1] = flush_vec4(st_e[1]);
        tile_checkpoints[ce + 2] = flush_vec4(st_r[0]);
        tile_checkpoints[ce + 3] = flush_vec4(st_r[1]);
        tile_checkpoints[ce + 4] = flush_vec4(st_d[0]);
        tile_checkpoints[ce + 5] = flush_vec4(st_d[1]);
        tile_checkpoints[ce + 6] = flush_vec4(st_nl[0]);
        tile_checkpoints[ce + 7] = flush_vec4(st_nl[1]);
        tile_checkpoints[ce + 8] = flush_vec4(st_d2[0]);
        tile_checkpoints[ce + 9] = flush_vec4(st_d2[1]);
        tile_checkpoints[ce + 10] = flush_vec4(st_play[0]);
        tile_checkpoints[ce + 11] = flush_vec4(st_play[1]);
    }

    Ok(StripDsFwdOutput {
        tile_checkpoints,
        y_s_outputs,
        e_outputs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::abi::StripDsUniforms;

    #[test]
    fn test_strip_ds_cpu_mono_parity_and_validation() {
        let mut p = [[0.0_f32; 4]; DS_PARAMS_VEC4_STRIDE];
        p[ds_param_slots::ALPHA] = [0.95, 0.92, 0.88, 0.97];
        p[ds_param_slots::BETA_SIGNED] = [0.25, -0.2, 0.15, 0.1];
        p[ds_param_slots::BETA_RECT] = [0.85, 0.7, 0.9, 0.6];
        p[ds_param_slots::STEREO_LINK] = [0.0; 4];
        p[ds_param_slots::VCA_THETA_LIN] = [0.05; 4];
        p[ds_param_slots::VCA_C_KNEE] = [0.25; 4];
        p[ds_param_slots::VCA_L_SCALE] = [-2.0; 4];
        p[ds_param_slots::VCA_SLOPE] = [0.6; 4];
        p[ds_param_slots::VCA_B_MAKEUP] = [0.1; 4];
        p[ds_param_slots::B_DYN] = [0.08; 4];
        p[ds_param_slots::S_DRIVE] = [2.2, 1.8, 2.5, 1.5];
        p[ds_param_slots::S_G_EVEN] = [0.15; 4];
        p[ds_param_slots::S_WF_MIX] = [0.2; 4];
        p[ds_param_slots::S_LIN_MIX] = [0.15; 4];

        let mut st_in = vec![[0.0_f32; 4]; 300 * 2];
        let mut mo_in = vec![[0.0_f32; 4]; 300];
        for t in 0..300 {
            let ph = (t as f32) * 0.08;
            let v = [
                0.5 * ph.sin(),
                -0.4 * ph.cos(),
                0.35 * (1.3 * ph).sin(),
                0.25,
            ];
            st_in[t * 2] = v;
            st_in[t * 2 + 1] = v;
            mo_in[t] = v;
        }
        let u = StripDsUniforms {
            num_frames: 300,
            num_tiles: 2,
            num_strips: 1,
            num_stems: 1,
            tile_start: 0,
            pass_mode: 0,
            mode_flags: 0,
            _pad0: 0,
        };
        let st = run_strip_ds_fwd_cpu(&StripDsFwdInput {
            uniforms: u,
            inputs: &st_in,
            p_carrier: &[],
            cell_params: &p,
            init_checkpoints: None,
        })
        .unwrap();
        let mo = run_strip_ds_fwd_cpu(&StripDsFwdInput {
            uniforms: StripDsUniforms {
                mode_flags: STRIP_DS_FLAG_MONO_4LANE,
                ..u
            },
            inputs: &mo_in,
            p_carrier: &[],
            cell_params: &p,
            init_checkpoints: None,
        })
        .unwrap();
        for t in 0..300 {
            for lane in 0..4 {
                assert_eq!(
                    mo.y_s_outputs[t][lane].to_bits(),
                    st.y_s_outputs[t * 2][lane].to_bits()
                );
            }
        }
        assert!(
            run_strip_ds_fwd_cpu(&StripDsFwdInput {
                uniforms: StripDsUniforms { num_frames: 0, ..u },
                inputs: &[],
                p_carrier: &[],
                cell_params: &p,
                init_checkpoints: None,
            })
            .is_err()
        );
        assert!(
            run_strip_ds_fwd_cpu(&StripDsFwdInput {
                uniforms: u,
                inputs: &st_in[..4],
                p_carrier: &[],
                cell_params: &p,
                init_checkpoints: None,
            })
            .is_err()
        );
        assert!(
            run_strip_ds_fwd_cpu(&StripDsFwdInput {
                uniforms: StripDsUniforms {
                    mode_flags: STRIP_DS_FLAG_HAS_P_CARRIER,
                    ..u
                },
                inputs: &st_in,
                p_carrier: &[],
                cell_params: &p,
                init_checkpoints: None,
            })
            .is_err()
        );
        assert!(
            run_strip_ds_adj_cpu(&crate::runner::types::StripDsAdjInput {
                uniforms: StripDsUniforms { num_frames: 0, ..u },
                inputs: &[],
                p_carrier: &[],
                cell_params: &p,
                tile_checkpoints: &[],
                upstream_adjs: &[],
                exit_boundary_adjs: None,
            })
            .is_err()
        );

        // Cover MONO_4LANE + MASTER_4X + HAS_P_CARRIER + stereo_link >= 1.0 + init/exit overrides
        p[ds_param_slots::STEREO_LINK] = [1.0, 0.5, 1.0, 0.25];
        p[ds_param_slots::W_P] = [0.25; 4];
        let n_sm = 16_usize;
        let init_c = [[0.01_f32; 4]; DS_CKPT_VEC4_STRIDE];
        let exit_b = [[0.02_f32; 4]; 6];
        for (flags, in_s, p_s, up_len) in [
            (
                STRIP_DS_FLAG_MASTER_4X | STRIP_DS_FLAG_HAS_P_CARRIER,
                &st_in[..n_sm * 2],
                &st_in[..n_sm * 2],
                n_sm * 4,
            ),
            (
                STRIP_DS_FLAG_MONO_4LANE | STRIP_DS_FLAG_MASTER_4X | STRIP_DS_FLAG_HAS_P_CARRIER,
                &mo_in[..n_sm],
                &mo_in[..n_sm],
                n_sm * 2,
            ),
        ] {
            let u_m = StripDsUniforms {
                num_frames: n_sm as u32,
                num_tiles: 1,
                num_strips: 1,
                num_stems: 1,
                tile_start: 0,
                pass_mode: 0,
                mode_flags: flags,
                _pad0: 0,
            };
            let f = run_strip_ds_fwd_cpu(&StripDsFwdInput {
                uniforms: u_m,
                inputs: in_s,
                p_carrier: p_s,
                cell_params: &p,
                init_checkpoints: Some(&init_c),
            })
            .unwrap();
            let a = run_strip_ds_adj_cpu(&crate::runner::types::StripDsAdjInput {
                uniforms: u_m,
                inputs: in_s,
                p_carrier: p_s,
                cell_params: &p,
                tile_checkpoints: &f.tile_checkpoints,
                upstream_adjs: &vec![[0.1_f32; 4]; up_len],
                exit_boundary_adjs: Some(&exit_b),
            })
            .unwrap();
            assert_eq!(a.entry_boundary_adjs.len(), 6);
        }
    }
}
