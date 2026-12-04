//! ZOH parameter resolution and clamping for [`super::OpTQuadStepState`] matching
//! `dnam_vm::graph::transport::quad::hydrate` (`ref[dsp.op-t.ring.declaration]`,
//! `ref[dsp.zoh.op-t-delays]`).

use core::f64::consts::{PI, TAU};

use dnam_kernels::{ETA_SHIMMER_LPF_POLE_48K, TANK_MAX_G_LIN_F32, TANK_MAX_SIGMA_SAT_F32};
use dnam_vm::math::{DC_BLOCKER_5HZ_48K_F32, TANK_DC_BLOCKER_48K_F32};

use crate::control::stability::{MIN_DELAY_CROSSBAR_SAMP, MIN_DELAY_CROSSBAR_V4_SAMP};

use super::super::super::super::model::TransportQuadF64;
use super::super::{OpTCbLfoContext, half_alpha_cubic_and_deriv};

const R_DC_MIN: f64 = 0.95;
const R_DC_MAX: f64 = dnam_kernels::MAX_PARALRU_R_F32 as f64;
const DAMP_MAX: f64 = 0.9995;
const DAMP_EFF_MAX: f64 = 0.999_95;
const LOOP_DC_ZOH_MIN: f64 = 1.0e-4;
const LOOP_DC_ZOH_MAX: f64 = 0.999_995;
const SIGMA_MIN: f64 = 1.0e-3;
const FREEZE_MAX: f64 = 0.999;
const MAX_PITCH_DOWN_NU: f64 = 0.75;
const MAX_PITCH_DOWN_U_SUB: f64 = 0.9999;
const _: () = assert!(
    R_DC_MIN < R_DC_MAX
        && DAMP_MAX < DAMP_EFF_MAX
        && LOOP_DC_ZOH_MIN < LOOP_DC_ZOH_MAX
        && FREEZE_MAX < 1.0
);

/// ZOH-resolved effective constants and analytic sensitivity multipliers for one `TransportQuad`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct OpTResolvedParams {
    pub sr: f64,
    pub scale: f64,
    pub max_tau: f64,
    pub d_eff: [f64; 4],
    pub d_open: [bool; 4],
    pub span_hyd: [f64; 4],
    pub span_tap: [f64; 4],
    pub span_open: [bool; 4],
    pub lfo_d_eff: [f64; 4],
    pub lfo_d_open: [bool; 4],
    pub lfo_rate_hz: f64,
    pub lfo_rate_open: bool,
    pub lfo_lane_src: [u8; 4],
    pub lfo_rate_ratio: [f64; 4],
    pub lfo_rate_ratio_open: [bool; 4],
    pub lfo_lane_hz: [f64; 4],
    pub lfo_lane_hz_open: [bool; 4],
    pub cb_lfo_hz: [f64; 4],
    pub cb_lfo_hz_open: [bool; 4],
    pub cb_lfo_skew: [f64; 4],
    pub cb_lfo_skew_open: [bool; 4],
    pub cb_phase_lead_frames: [f64; 4],
    pub ramp_rate_hz: f64,
    pub ramp_rate_open: bool,
    pub lfo_phase_off_q16: [u16; 4],
    pub ramp_phase_off_q16: [u16; 4],
    pub mu_freeze: f64,
    pub mu_freeze_open: bool,
    pub taper: f64,
    pub g_loop_eff: f64,
    pub dg_loop_eff_dg_base: f64,
    pub d_g_loop_eff_d_max_nu: f64,
    pub max_nu_arg_ties: [f64; 4],
    pub half_alpha: f64,
    pub d_half_dg_eff: f64,
    pub d_half_d_mu: f64,
    pub sigma_sat: f64,
    pub sigma_open: bool,
    pub inv_sigma_23: f64,
    pub r_dc_eff: f64,
    pub dr_dc_eff: f64,
    pub damp_eff: f64,
    pub ddamp_eff: f64,
    pub wet_dc_pole: f64,
    pub alpha_loop_dc: f64,
    pub alpha_wet_dc: f64,
    pub cos_psi: f64,
    pub sin_psi: f64,
    pub fb_psi_open: bool,
    pub c_scat: f64,
    pub s_scat: f64,
    pub scat_psi: f64,
    pub scat_open: bool,
    pub window_depth: f64,
    pub window_depth_open: bool,
    pub lfo_lane_static: [bool; 4],
    pub s_lfo_const: [f64; 4],
    pub c_lfo_const: [f64; 4],
    pub s_lfo_raw_const: [f64; 4],
    pub c_lfo_raw_const: [f64; 4],
    pub ramp_static: bool,
    pub phi_ramp_const: [f64; 4],
    pub du_dphi_const: [f64; 4],
    pub h_win_const: [f64; 4],
    pub dh_du_const: [f64; 4],
    pub click_guard_raw_const: [f64; 4],
    pub mu_win_const: [f64; 4],
    pub win_w_const: [f64; 4],
    pub input_gains: [f64; 4],
    pub input_gain_open: [bool; 4],
    pub wet_tap_l: [f64; 4],
    pub wet_tap_l_open: [bool; 4],
    pub wet_tap_r: [f64; 4],
    pub wet_tap_r_open: [bool; 4],
    pub m_tap: [f64; 4],
    pub m_tap_open: [bool; 4],
    pub m_series: [f64; 6],
    pub m_series_open: [bool; 6],
    pub m_fb_alpha: f64,
    pub m_fb_alpha_open: bool,
    pub m_fb_cos_beta: f64,
    pub m_fb_sin_beta: f64,
    pub m_fb_beta_open: bool,
    pub am_depth: f64,
    pub am_depth_open: bool,
    pub eta_even: f64,
    pub eta_even_open: bool,
    pub eta_lpf_pole: f64,
    pub alpha_sum_fb: f64,
    pub alpha_sum_fb_open: bool,
    pub freeze_ortho_mix: f64,
    pub freeze_ortho_mix_open: bool,
    pub ap_delays: [usize; 4],
    pub ap_g_eff: [f64; 4],
    pub ap_g_open: [bool; 4],
    pub cb_tap_mask: u8,
    pub d_os_tap: [f64; 4],
    pub need_dual: bool,
    pub sub_d_os_in_v_read: bool,
    pub has_any_ap: bool,
    pub tau_const_lane: [bool; 4],
    pub all_tau_const: bool,
    pub dk_const: [usize; 4],
    pub mu_const: [f64; 4],
    pub win_w_eff_const: [f64; 4],
    pub max_dk_bound: usize,
    pub zero_g_loop: bool,
    pub zero_damp: bool,
    pub zero_freeze: bool,
    pub zero_fb_psi: bool,
    pub zero_half_alpha: bool,
    pub any_in_l: bool,
    pub any_in_r: bool,
    pub any_wet_l: bool,
    pub any_wet_r: bool,
}

impl OpTResolvedParams {
    pub(crate) fn from_quad_with_wet_dc(
        tq: &TransportQuadF64,
        sample_rate_hz: f64,
        n_frames: usize,
        wet_dc_pole_48k: f64,
    ) -> Self {
        Self::from_quad_with_os(tq, sample_rate_hz, n_frames, wet_dc_pole_48k, 0, [0.0; 4])
    }

    pub(crate) fn from_quad_with_os(
        tq: &TransportQuadF64,
        sample_rate_hz: f64,
        n_frames: usize,
        wet_dc_pole_48k: f64,
        cb_tap_mask: u8,
        d_os_tap: [f64; 4],
    ) -> Self {
        let cb_default = OpTCbLfoContext::default();
        Self::from_quad_with_os_and_cb(
            tq,
            sample_rate_hz,
            n_frames,
            wet_dc_pole_48k,
            (cb_tap_mask, d_os_tap, &cb_default),
        )
    }

    pub(crate) fn from_quad_with_os_and_cb(
        tq: &TransportQuadF64,
        sample_rate_hz: f64,
        n_frames: usize,
        wet_dc_pole_48k: f64,
        cb_os: (u8, [f64; 4], &OpTCbLfoContext),
    ) -> Self {
        let (cb_tap_mask, d_os_tap, cb_lfo) = cb_os;
        let sr = if sample_rate_hz.is_finite() && sample_rate_hz > 0.0 {
            sample_rate_hz
        } else {
            48_000.0
        };
        let rho_vm = 48_000.0 / sr;
        let scale = 1.0 / rho_vm;
        let exact_48k = (rho_vm - 1.0).abs() <= 1.0e-12;
        let tau_min = MIN_DELAY_CROSSBAR_SAMP;
        let tau_floor: [f64; 4] = core::array::from_fn(|k| {
            if (cb_tap_mask & (1 << k)) != 0 {
                MIN_DELAY_CROSSBAR_V4_SAMP
            } else {
                MIN_DELAY_CROSSBAR_SAMP
            }
        });
        let max_floor = tau_floor.iter().copied().fold(tau_min, f64::max);
        let max_tau = (n_frames as f64)
            .max(max_floor + 4.0)
            .min(240_000.0 * scale);
        let max_span = (max_tau - tau_min).max(0.0);

        let freeze_raw = if tq.freeze_mix.is_finite() {
            tq.freeze_mix
        } else {
            0.0
        };
        let mu_freeze = freeze_raw.clamp(0.0, FREEZE_MAX);
        let mu_freeze_open =
            tq.freeze_mix.is_finite() && tq.freeze_mix >= 0.0 && tq.freeze_mix < FREEZE_MAX;
        let taper = 1.0 - mu_freeze;

        let mut d_eff = [tau_min; 4];
        let mut d_open = [false; 4];
        let mut span_hyd = [0.0_f64; 4];
        let mut span_tap = [0.0_f64; 4];
        let mut span_open = [false; 4];
        let mut lfo_d_eff = [0.0_f64; 4];
        let mut lfo_d_open = [false; 4];
        let mut ap_delays = [0_usize; 4];
        let mut ap_g_eff = [0.0_f64; 4];
        let mut ap_g_open = [false; 4];

        for k in 0..4 {
            let floor_k = tau_floor[k];
            let d_w = if tq.delay_samples[k].is_finite() {
                tq.delay_samples[k].clamp(floor_k, 240_000.0)
            } else {
                floor_k
            };
            let d_s = d_w * scale;
            d_eff[k] = d_s.clamp(tau_min, max_tau);
            d_open[k] = tq.delay_samples[k].is_finite()
                && tq.delay_samples[k] > floor_k
                && tq.delay_samples[k] < 240_000.0
                && d_s > tau_min
                && d_s < max_tau;

            let sp_w = if tq.ramp_spans_samples[k].is_finite() {
                tq.ramp_spans_samples[k].clamp(0.0, 48_000.0)
            } else {
                0.0
            };
            let sp_s = sp_w * scale;
            span_hyd[k] = sp_s.clamp(0.0, max_span);
            span_tap[k] = span_hyd[k] * taper;
            span_open[k] = tq.ramp_spans_samples[k].is_finite()
                && tq.ramp_spans_samples[k] >= 0.0
                && tq.ramp_spans_samples[k] < 48_000.0
                && sp_s < max_span;

            let ld_w = if tq.lfo_depths[k].is_finite() {
                tq.lfo_depths[k].clamp(0.0, 512.0)
            } else {
                0.0
            };
            lfo_d_eff[k] = ld_w * scale * taper;
            lfo_d_open[k] =
                tq.lfo_depths[k].is_finite() && tq.lfo_depths[k] >= 0.0 && tq.lfo_depths[k] < 512.0;

            if tq.allpass_delays[k] > 0 {
                ap_delays[k] = ((f64::from(tq.allpass_delays[k]) * scale).round() as usize).max(1);
            }
            let ag = if tq.allpass_g[k].is_finite() {
                tq.allpass_g[k].clamp(-0.75, 0.75)
            } else {
                0.0
            };
            ap_g_eff[k] = ag * taper;
            ap_g_open[k] = tq.allpass_g[k].is_finite() && tq.allpass_g[k].abs() < 0.75;
        }

        let lfo_rate_hz = if tq.lfo_rate_hz.is_finite() {
            tq.lfo_rate_hz.clamp(0.0, 16.0)
        } else {
            0.0
        };
        let lfo_rate_open =
            tq.lfo_rate_hz.is_finite() && tq.lfo_rate_hz >= 0.0 && tq.lfo_rate_hz < 16.0;
        let mut lfo_lane_src = [0_u8; 4];
        let mut lfo_rate_ratio = [1.0_f64; 4];
        let mut lfo_rate_ratio_open = [false; 4];
        let mut lfo_lane_hz = [0.0_f64; 4];
        let mut lfo_lane_hz_open = [false; 4];
        let mut cb_lfo_hz = [0.0_f64; 4];
        let mut cb_lfo_hz_open = [false; 4];
        let mut cb_lfo_skew = [0.0_f64; 4];
        let mut cb_lfo_skew_open = [false; 4];
        let mut cb_phase_lead_frames = [0.0_f64; 4];
        for j in 0..4 {
            let hz_raw = cb_lfo.lfo_base_hz[j];
            cb_lfo_hz[j] = if hz_raw.is_finite() {
                hz_raw.clamp(0.0, 16.0)
            } else {
                0.0
            };
            cb_lfo_hz_open[j] = hz_raw.is_finite() && (0.0..16.0).contains(&hz_raw);
            let sk_raw = cb_lfo.lfo_skew[j];
            cb_lfo_skew[j] = if sk_raw.is_finite() {
                sk_raw.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            cb_lfo_skew_open[j] = sk_raw.is_finite() && sk_raw.abs() < 1.0;
        }
        for k in 0..4 {
            let src = tq.lfo_lane_src(k);
            lfo_lane_src[k] = src;
            let r_raw = tq.lfo_rate_ratio[k];
            let ratio = if r_raw.is_finite() {
                r_raw.clamp(0.0, 16.0)
            } else {
                1.0
            };
            lfo_rate_ratio[k] = ratio;
            lfo_rate_ratio_open[k] = r_raw.is_finite() && (0.0..16.0).contains(&r_raw);
            let base_hz = if (1..=4).contains(&src) {
                if (ratio - 1.0).abs() <= 1.0e-6 {
                    cb_phase_lead_frames[k] = cb_lfo.ctrl_stride_frames as f64;
                }
                cb_lfo_hz[usize::from(src - 1)]
            } else {
                lfo_rate_hz
            };
            let f_raw = base_hz * ratio;
            lfo_lane_hz[k] = f_raw.clamp(0.0, 16.0);
            lfo_lane_hz_open[k] = f_raw <= 16.0;
        }
        let ramp_rate_hz = if tq.ramp_rate_hz.is_finite() {
            tq.ramp_rate_hz.clamp(-64.0, 64.0)
        } else {
            0.0
        };
        let ramp_rate_open = tq.ramp_rate_hz.is_finite() && tq.ramp_rate_hz.abs() < 64.0;

        let g_max = f64::from(TANK_MAX_G_LIN_F32);
        let g_loop = if tq.g_loop.is_finite() {
            tq.g_loop.clamp(-g_max, g_max)
        } else {
            0.0
        };
        let g_loop_open = tq.g_loop.is_finite() && tq.g_loop.abs() < g_max;

        let ramp_frac = ramp_rate_hz / sr;
        let mut nu_arr = [0.0_f64; 4];
        let mut max_nu = 0.0_f64;
        for k in 0..4 {
            let nu = (span_hyd[k] * ramp_frac).clamp(0.0, MAX_PITCH_DOWN_NU);
            nu_arr[k] = nu;
            if nu > max_nu {
                max_nu = nu;
            }
        }
        let mut max_nu_arg_ties = [0.0_f64; 4];
        if max_nu > 0.0 && max_nu < MAX_PITCH_DOWN_NU {
            let tie_cnt = nu_arr
                .iter()
                .filter(|&&nu| (nu - max_nu).abs() <= 1.0e-15)
                .count();
            if tie_cnt > 0 {
                let w = 1.0 / (tie_cnt as f64);
                for k in 0..4 {
                    if (nu_arr[k] - max_nu).abs() <= 1.0e-15 {
                        max_nu_arg_ties[k] = w;
                    }
                }
            }
        }
        let sqrt_u = if max_nu <= 0.0 {
            1.0
        } else {
            (1.0 - max_nu.min(MAX_PITCH_DOWN_U_SUB)).max(0.0).sqrt()
        };
        let g_eff_raw = g_loop * sqrt_u;
        let g_loop_eff = g_eff_raw.clamp(-g_max, g_max);
        let dg_loop_eff_dg_base = if g_loop_open && g_eff_raw.abs() < g_max {
            sqrt_u
        } else {
            0.0
        };
        let d_g_loop_eff_d_max_nu = if max_nu > 0.0
            && max_nu < MAX_PITCH_DOWN_NU
            && sqrt_u > 1.0e-9
            && g_eff_raw.abs() < g_max
        {
            -0.5 * g_loop / sqrt_u
        } else {
            0.0
        };

        let (half_alpha, d_half_dg_eff) = half_alpha_cubic_and_deriv(g_loop_eff, mu_freeze);
        let alpha_cubic_only = if taper > 1.0e-12 {
            half_alpha / taper
        } else {
            let g_clamped = g_loop_eff.abs().max(0.5);
            0.5 * ((0.9992_f64 / g_clamped - 1.0) * 4.0).clamp(0.0, 1.0)
        };
        let d_half_d_mu = if mu_freeze_open {
            -alpha_cubic_only
        } else {
            0.0
        };

        let sig_max = f64::from(TANK_MAX_SIGMA_SAT_F32);
        let sigma_sat = if tq.sigma_knee.is_finite() {
            tq.sigma_knee.clamp(SIGMA_MIN, sig_max)
        } else {
            sig_max
        };
        let sigma_open =
            tq.sigma_knee.is_finite() && tq.sigma_knee > SIGMA_MIN && tq.sigma_knee < sig_max;
        let inv_sigma_23 = 2.0 / (3.0 * sigma_sat);

        let r_dc_fallback = f64::from(TANK_DC_BLOCKER_48K_F32);
        let r_dc_ref = if tq.r_dc.is_finite() {
            tq.r_dc.clamp(R_DC_MIN, R_DC_MAX)
        } else {
            r_dc_fallback
        };
        let (r_dc_eff, dr_dc_eff) = if exact_48k {
            let d = if tq.r_dc.is_finite() && tq.r_dc > R_DC_MIN && tq.r_dc < R_DC_MAX {
                1.0
            } else {
                0.0
            };
            (r_dc_ref.clamp(LOOP_DC_ZOH_MIN, LOOP_DC_ZOH_MAX), d)
        } else {
            let r_e = r_dc_ref
                .powf(rho_vm)
                .clamp(LOOP_DC_ZOH_MIN, LOOP_DC_ZOH_MAX);
            let d = if tq.r_dc.is_finite()
                && tq.r_dc > R_DC_MIN
                && tq.r_dc < R_DC_MAX
                && r_e < LOOP_DC_ZOH_MAX
            {
                rho_vm * r_dc_ref.powf(rho_vm - 1.0)
            } else {
                0.0
            };
            (r_e, d)
        };

        let damp_ref = if tq.damp_pole.is_finite() {
            tq.damp_pole.clamp(0.0, DAMP_MAX)
        } else {
            0.0
        };
        let (damp_eff, ddamp_eff) = if damp_ref <= 1.0e-7 {
            (0.0, 0.0)
        } else if exact_48k {
            let d = if tq.damp_pole.is_finite() && tq.damp_pole > 1.0e-7 && tq.damp_pole < DAMP_MAX
            {
                1.0
            } else {
                0.0
            };
            (damp_ref.clamp(0.0, DAMP_EFF_MAX), d)
        } else {
            let d_e = damp_ref.powf(rho_vm).clamp(0.0, DAMP_EFF_MAX);
            let d = if tq.damp_pole.is_finite()
                && tq.damp_pole > 1.0e-7
                && tq.damp_pole < DAMP_MAX
                && d_e < DAMP_EFF_MAX
            {
                rho_vm * damp_ref.powf(rho_vm - 1.0)
            } else {
                0.0
            };
            (d_e, d)
        };

        let wet_dc_base =
            if wet_dc_pole_48k.is_finite() && wet_dc_pole_48k > 0.8 && wet_dc_pole_48k < 1.0 {
                wet_dc_pole_48k
            } else {
                f64::from(DC_BLOCKER_5HZ_48K_F32)
            };
        let wet_dc_pole = if exact_48k {
            wet_dc_base.clamp(LOOP_DC_ZOH_MIN, LOOP_DC_ZOH_MAX)
        } else {
            wet_dc_base
                .powf(rho_vm)
                .clamp(LOOP_DC_ZOH_MIN, LOOP_DC_ZOH_MAX)
        };

        let fb_psi = if tq.fb_psi.is_finite() {
            tq.fb_psi.clamp(-PI, PI)
        } else {
            0.0
        };
        let (sin_psi, cos_psi) = fb_psi.sin_cos();
        let fb_psi_open = tq.fb_psi.is_finite() && tq.fb_psi.abs() < PI;

        let scat_psi = if tq.scat_psi.is_finite() {
            tq.scat_psi.clamp(-PI, PI)
        } else {
            0.0
        };
        let scat_eff = scat_psi * taper;
        let (s_scat, c_scat) = scat_eff.sin_cos();
        let scat_open = tq.scat_psi.is_finite() && tq.scat_psi.abs() < PI;

        let window_depth = if tq.window_depth.is_finite() {
            tq.window_depth.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let window_depth_open =
            tq.window_depth.is_finite() && tq.window_depth >= 0.0 && tq.window_depth < 1.0;

        let lfo_lane_static = lfo_lane_hz.map(|f| f == 0.0);
        let ramp_static = ramp_rate_hz == 0.0;
        let mut s_lfo_raw_const = [0.0_f64; 4];
        let mut c_lfo_raw_const = [1.0_f64; 4];
        let mut s_lfo_const = [0.0_f64; 4];
        let mut c_lfo_const = [1.0_f64; 4];
        let mut phi_ramp_const = [0.0_f64; 4];
        let mut du_dphi_const = [2.0_f64; 4];
        let mut h_win_const = [0.0_f64; 4];
        let mut dh_du_const = [0.0_f64; 4];
        let click_guard_raw_const = [-1.0_f64; 4];
        let mu_win_const = [window_depth; 4];
        let mut win_w_const = [1.0_f64; 4];
        for k in 0..4 {
            let lfo_ph = f64::from(tq.lfo_phase_off_q16[k]) / 65_536.0;
            let (sr_0, cr_0) = (TAU * lfo_ph).sin_cos();
            s_lfo_raw_const[k] = sr_0;
            c_lfo_raw_const[k] = cr_0;
            let beta = if (1..=4).contains(&lfo_lane_src[k]) {
                cb_lfo_skew[usize::from(lfo_lane_src[k] - 1)]
            } else {
                0.0
            };
            s_lfo_const[k] = sr_0 + beta * (2.0 * cr_0 * sr_0);
            c_lfo_const[k] = cr_0 + beta * (2.0 * cr_0 * cr_0 - 1.0);
            let phi_r = (f64::from(tq.ramp_phase_off_q16[k]) / 65_536.0).rem_euclid(1.0);
            let (u_tri, du_dp) = if phi_r <= 0.5 {
                (2.0 * phi_r, 2.0)
            } else {
                (2.0 * (1.0 - phi_r), -2.0)
            };
            let h_w = u_tri * u_tri * (3.0 - 2.0 * u_tri);
            phi_ramp_const[k] = phi_r;
            du_dphi_const[k] = du_dp;
            h_win_const[k] = h_w;
            dh_du_const[k] = 6.0 * u_tri * (1.0 - u_tri);
            win_w_const[k] = (1.0 - window_depth) + window_depth * h_w;
        }

        let input_gains = tq.input_gains.map(|v| {
            if v.is_finite() {
                v.clamp(-2.0, 2.0)
            } else {
                0.0
            }
        });
        let input_gain_open = tq.input_gains.map(|v| v.is_finite() && v.abs() < 2.0);
        let wet_tap_l = tq.wet_tap_l.map(|v| {
            if v.is_finite() {
                v.clamp(-2.0, 2.0)
            } else {
                0.0
            }
        });
        let wet_tap_l_open = tq.wet_tap_l.map(|v| v.is_finite() && v.abs() < 2.0);
        let wet_tap_r = tq.wet_tap_r.map(|v| {
            if v.is_finite() {
                v.clamp(-2.0, 2.0)
            } else {
                0.0
            }
        });
        let wet_tap_r_open = tq.wet_tap_r.map(|v| v.is_finite() && v.abs() < 2.0);
        let m_tap = tq.m_tap.map(|v| {
            if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                1.0
            }
        });
        let m_tap_open = tq.m_tap.map(|v| v.is_finite() && v > 0.0 && v <= 1.0);
        let m_series = tq.m_series.map(|v| {
            if v.is_finite() {
                v.clamp(-2.0, 2.0)
            } else {
                0.0
            }
        });
        let m_series_open = tq.m_series.map(|v| v.is_finite() && v.abs() < 2.0);
        let m_fb_alpha = if tq.m_fb_alpha.is_finite() {
            tq.m_fb_alpha.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let m_fb_alpha_open =
            tq.m_fb_alpha.is_finite() && tq.m_fb_alpha > 0.0 && tq.m_fb_alpha <= 1.0;
        let m_fb_beta = if tq.m_fb_beta.is_finite() {
            tq.m_fb_beta.clamp(-PI, PI)
        } else {
            0.0
        };
        let (m_fb_sin_beta, m_fb_cos_beta) = m_fb_beta.sin_cos();
        let m_fb_beta_open = tq.m_fb_beta.is_finite() && tq.m_fb_beta.abs() < PI;
        let am_depth = if tq.am_depth.is_finite() {
            tq.am_depth.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let am_depth_open = tq.am_depth.is_finite() && tq.am_depth.abs() < 1.0;
        let eta_even = if tq.eta_even.is_finite() {
            tq.eta_even.clamp(-0.5, 0.5)
        } else {
            0.0
        };
        let eta_even_open = tq.eta_even.is_finite() && tq.eta_even.abs() < 0.5;
        let eta_base = f64::from(ETA_SHIMMER_LPF_POLE_48K);
        let eta_lpf_pole = if exact_48k {
            eta_base.clamp(LOOP_DC_ZOH_MIN, LOOP_DC_ZOH_MAX)
        } else {
            eta_base
                .powf(rho_vm)
                .clamp(LOOP_DC_ZOH_MIN, LOOP_DC_ZOH_MAX)
        };
        let alpha_sum_fb = if tq.alpha_sum_fb.is_finite() {
            tq.alpha_sum_fb.clamp(-0.5, 0.5)
        } else {
            0.0
        };
        let alpha_sum_fb_open = tq.alpha_sum_fb.is_finite() && tq.alpha_sum_fb.abs() < 0.5;
        let freeze_ortho_mix = if tq.freeze_ortho_mix.is_finite() {
            tq.freeze_ortho_mix.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let freeze_ortho_mix_open = tq.freeze_ortho_mix.is_finite()
            && tq.freeze_ortho_mix >= 0.0
            && tq.freeze_ortho_mix < 1.0;

        let has_cb = cb_tap_mask != 0 && d_os_tap.iter().any(|&d| d > 0.0);
        let has_wet = (0..4).any(|k| {
            m_tap[k] != 0.0 && (wet_tap_l[k].abs() > 1.0e-12 || wet_tap_r[k].abs() > 1.0e-12)
        });
        let has_fb_or_wet =
            has_wet || g_loop_eff.abs() > 1.0e-12 || mu_freeze > 0.0 || alpha_sum_fb != 0.0;
        let need_dual = has_cb && has_fb_or_wet;
        let sub_d_os_in_v_read = has_cb && !need_dual;
        let has_any_ap = ap_delays.iter().any(|&d| d > 0);

        let tau_const_lane: [bool; 4] = core::array::from_fn(|k| {
            (lfo_lane_static[k] || lfo_d_eff[k] == 0.0)
                && (ramp_static || (span_tap[k] == 0.0 && window_depth == 0.0))
        });
        let all_tau_const = tau_const_lane.iter().all(|&b| b);
        let mut dk_const = [MIN_DELAY_CROSSBAR_SAMP as usize; 4];
        let mut mu_const = [0.0_f64; 4];
        let mut win_w_eff_const = [1.0_f64; 4];
        let mut max_dk_bound = MIN_DELAY_CROSSBAR_SAMP as usize;
        for k in 0..4 {
            let tau_raw_k = d_eff[k]
                + (if lfo_d_eff[k] == 0.0 {
                    0.0
                } else {
                    lfo_d_eff[k] * s_lfo_const[k]
                })
                + (if span_tap[k] == 0.0 {
                    0.0
                } else {
                    span_tap[k] * (phi_ramp_const[k] - 0.5)
                });
            let tau_prim_k = if sub_d_os_in_v_read {
                (tau_raw_k - d_os_tap[k]).clamp(MIN_DELAY_CROSSBAR_SAMP, max_tau)
            } else {
                tau_raw_k.clamp(MIN_DELAY_CROSSBAR_SAMP, max_tau)
            };
            let dk_k = (tau_prim_k.floor() as usize).max(MIN_DELAY_CROSSBAR_SAMP as usize);
            dk_const[k] = dk_k;
            mu_const[k] = (tau_prim_k - (dk_k as f64)).clamp(0.0, 1.0);
            win_w_eff_const[k] = if ramp_static { win_w_const[k] } else { 1.0 };

            let tau_upper_k = (d_eff[k] + 2.0 * lfo_d_eff[k].abs() + 0.5 * span_tap[k].abs())
                .clamp(MIN_DELAY_CROSSBAR_SAMP, max_tau);
            let dk_upper_k = (tau_upper_k.floor() as usize).max(MIN_DELAY_CROSSBAR_SAMP as usize);
            if dk_upper_k > max_dk_bound {
                max_dk_bound = dk_upper_k;
            }
        }
        let zero_g_loop = g_loop_eff == 0.0;
        let zero_damp = damp_eff == 0.0;
        let zero_freeze = mu_freeze == 0.0;
        let zero_fb_psi = (cos_psi - 1.0).abs() <= 1.0e-15 && sin_psi == 0.0;
        let zero_half_alpha = half_alpha == 0.0;
        let any_in_l = input_gains[0] != 0.0 || input_gains[2] != 0.0;
        let any_in_r = input_gains[1] != 0.0 || input_gains[3] != 0.0;
        let any_wet_l = (0..4).any(|k| m_tap[k] != 0.0 && wet_tap_l[k] != 0.0);
        let any_wet_r = (0..4).any(|k| m_tap[k] != 0.0 && wet_tap_r[k] != 0.0);

        Self {
            sr,
            scale,
            max_tau,
            d_eff,
            d_open,
            span_hyd,
            span_tap,
            span_open,
            lfo_d_eff,
            lfo_d_open,
            lfo_rate_hz,
            lfo_rate_open,
            lfo_lane_src,
            lfo_rate_ratio,
            lfo_rate_ratio_open,
            lfo_lane_hz,
            lfo_lane_hz_open,
            cb_lfo_hz,
            cb_lfo_hz_open,
            cb_lfo_skew,
            cb_lfo_skew_open,
            cb_phase_lead_frames,
            ramp_rate_hz,
            ramp_rate_open,
            lfo_phase_off_q16: tq.lfo_phase_off_q16,
            ramp_phase_off_q16: tq.ramp_phase_off_q16,
            mu_freeze,
            mu_freeze_open,
            taper,
            g_loop_eff,
            dg_loop_eff_dg_base,
            d_g_loop_eff_d_max_nu,
            max_nu_arg_ties,
            half_alpha,
            d_half_dg_eff,
            d_half_d_mu,
            sigma_sat,
            sigma_open,
            inv_sigma_23,
            r_dc_eff,
            dr_dc_eff,
            damp_eff,
            ddamp_eff,
            wet_dc_pole,
            alpha_loop_dc: 0.5 * (1.0 + r_dc_eff),
            alpha_wet_dc: 0.5 * (1.0 + wet_dc_pole),
            cos_psi,
            sin_psi,
            fb_psi_open,
            c_scat,
            s_scat,
            scat_psi,
            scat_open,
            window_depth,
            window_depth_open,
            lfo_lane_static,
            s_lfo_const,
            c_lfo_const,
            s_lfo_raw_const,
            c_lfo_raw_const,
            ramp_static,
            phi_ramp_const,
            du_dphi_const,
            h_win_const,
            dh_du_const,
            click_guard_raw_const,
            mu_win_const,
            win_w_const,
            input_gains,
            input_gain_open,
            wet_tap_l,
            wet_tap_l_open,
            wet_tap_r,
            wet_tap_r_open,
            m_tap,
            m_tap_open,
            m_series,
            m_series_open,
            m_fb_alpha,
            m_fb_alpha_open,
            m_fb_cos_beta,
            m_fb_sin_beta,
            m_fb_beta_open,
            am_depth,
            am_depth_open,
            eta_even,
            eta_even_open,
            eta_lpf_pole,
            alpha_sum_fb,
            alpha_sum_fb_open,
            freeze_ortho_mix,
            freeze_ortho_mix_open,
            ap_delays,
            ap_g_eff,
            ap_g_open,
            cb_tap_mask,
            d_os_tap,
            need_dual,
            sub_d_os_in_v_read,
            has_any_ap,
            tau_const_lane,
            all_tau_const,
            dk_const,
            mu_const,
            win_w_eff_const,
            max_dk_bound,
            zero_g_loop,
            zero_damp,
            zero_freeze,
            zero_fb_psi,
            zero_half_alpha,
            any_in_l,
            any_in_r,
            any_wet_l,
            any_wet_r,
        }
    }
}
