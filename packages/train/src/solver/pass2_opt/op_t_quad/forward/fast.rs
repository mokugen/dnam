//! Allocation-free forward-only `Op-T` `TransportQuad` evaluator with circular L1-resident
//! delay rings, invariant hoisting, zero-input fast skips, and optional precomputed LFO/ramp
//! modulation schedules (`ref[dsp.op-t.reader.catmull-rom]`).

use core::f64::consts::TAU;

use dnam_kernels::TANK_MAX_V_CEIL_F32;

use crate::control::stability::MIN_DELAY_CROSSBAR_SAMP;

use super::super::{apply_so4_even_f64, apply_so4_odd_f64};
use super::resolve::OpTResolvedParams;

/// Precomputed per-frame modulation step `(dk, mu, win_w)` for time-varying `Op-T` quads.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct OpTModStep {
    pub dk: [usize; 4],
    pub mu: [f64; 4],
    pub win_w: [f64; 4],
}

/// Reusable per-frame modulation schedule computed once across many feature columns.
#[derive(Clone, Debug, Default)]
pub(crate) struct OpTModSchedule {
    pub steps: Vec<OpTModStep>,
}

impl OpTModSchedule {
    pub(crate) fn build_into(&mut self, p: &OpTResolvedParams, n: usize) {
        self.steps.clear();
        self.steps.reserve(n);
        if p.all_tau_const {
            self.steps.resize(
                n,
                OpTModStep {
                    dk: p.dk_const,
                    mu: p.mu_const,
                    win_w: p.win_w_eff_const,
                },
            );
            return;
        }
        let ramp_active = p.ramp_rate_hz.abs() > 1.0e-6;
        for t in 0..n {
            let tf = t as f64;
            let mut step = OpTModStep {
                dk: p.dk_const,
                mu: p.mu_const,
                win_w: p.win_w_eff_const,
            };
            for k in 0..4 {
                if !p.tau_const_lane[k] {
                    let (dk, mu, ww) = eval_lane_mod_at(p, tf, k, ramp_active);
                    step.dk[k] = dk;
                    step.mu[k] = mu;
                    step.win_w[k] = ww;
                }
            }
            self.steps.push(step);
        }
    }
}

/// Reusable circular ring & allpass scratch storage for zero-allocation forward `Op-T` runs.
#[derive(Clone, Debug, Default)]
pub(crate) struct OpTForwardWorkspace {
    ring: Vec<[f64; 4]>,
    ap_buf: Vec<[f64; 4]>,
}

impl OpTForwardWorkspace {
    fn prepare_rings(&mut self, p: &OpTResolvedParams) -> (usize, usize) {
        let ring_cap = (p.max_dk_bound + 4).next_power_of_two().max(8);
        if self.ring.len() < ring_cap {
            self.ring.resize(ring_cap, [0.0; 4]);
        }
        self.ring[..ring_cap].fill([0.0; 4]);

        let ap_cap = if p.has_any_ap {
            let max_ap = p.ap_delays.iter().copied().max().unwrap_or(0);
            let cap = (max_ap + 2).next_power_of_two().max(4);
            if self.ap_buf.len() < cap {
                self.ap_buf.resize(cap, [0.0; 4]);
            }
            self.ap_buf[..cap].fill([0.0; 4]);
            cap
        } else {
            0
        };
        (ring_cap, ap_cap)
    }
}

/// Destination slices for forward-only `Op-T` evaluation.
pub(crate) enum OpTOutTarget<'a> {
    Stereo {
        out_l: &'a mut [f64],
        out_r: &'a mut [f64],
        add: bool,
    },
    SingleChannel {
        out: &'a mut [f64],
        is_right: bool,
        add: bool,
    },
}

#[inline]
fn eval_lane_mod_at(
    p: &OpTResolvedParams,
    tf: f64,
    k: usize,
    ramp_active: bool,
) -> (usize, f64, f64) {
    let s_lfo = if p.lfo_lane_static[k] {
        p.s_lfo_const[k]
    } else if p.lfo_d_eff[k] == 0.0 {
        0.0
    } else {
        let lfo_ph = (tf + p.cb_phase_lead_frames[k]) * p.lfo_lane_hz[k] / p.sr
            + f64::from(p.lfo_phase_off_q16[k]) / 65_536.0;
        let (s_raw, c_raw) = (TAU * lfo_ph).sin_cos();
        let beta = if (1..=4).contains(&p.lfo_lane_src[k]) {
            p.cb_lfo_skew[usize::from(p.lfo_lane_src[k] - 1)]
        } else {
            0.0
        };
        s_raw + beta * (2.0 * c_raw * s_raw)
    };
    let (phi_ramp, win_w) = if p.ramp_static {
        (p.phi_ramp_const[k], p.win_w_const[k])
    } else if p.span_tap[k] == 0.0 && p.window_depth == 0.0 {
        (0.0, 1.0)
    } else {
        let phi_r = (tf * p.ramp_rate_hz / p.sr + f64::from(p.ramp_phase_off_q16[k]) / 65_536.0)
            .rem_euclid(1.0);
        let u_tri = if phi_r <= 0.5 {
            2.0 * phi_r
        } else {
            2.0 * (1.0 - phi_r)
        };
        let hw = u_tri * u_tri * (3.0 - 2.0 * u_tri);
        let abs_span = if ramp_active {
            p.span_tap[k].abs()
        } else {
            0.0
        };
        let cg = ((abs_span - 0.25) * 4.0).clamp(0.0, 1.0);
        let mu_w = p.window_depth.max(cg);
        (phi_r, (1.0 - mu_w) + mu_w * hw)
    };
    let tau_raw = p.d_eff[k] + p.lfo_d_eff[k] * s_lfo + p.span_tap[k] * (phi_ramp - 0.5);
    let tau_prim = if p.sub_d_os_in_v_read {
        (tau_raw - p.d_os_tap[k]).clamp(MIN_DELAY_CROSSBAR_SAMP, p.max_tau)
    } else {
        tau_raw.clamp(MIN_DELAY_CROSSBAR_SAMP, p.max_tau)
    };
    let dk = (tau_prim.floor() as usize).max(MIN_DELAY_CROSSBAR_SAMP as usize);
    let mu = (tau_prim - (dk as f64)).clamp(0.0, 1.0);
    (dk, mu, win_w)
}

#[inline]
fn eval_lane_lfo_cs(p: &OpTResolvedParams, tf: f64, k: usize) -> (f64, f64) {
    if p.lfo_lane_static[k] {
        return (p.c_lfo_const[k], p.s_lfo_const[k]);
    }
    let lfo_ph = (tf + p.cb_phase_lead_frames[k]) * p.lfo_lane_hz[k] / p.sr
        + f64::from(p.lfo_phase_off_q16[k]) / 65_536.0;
    let (s_raw, c_raw) = (TAU * lfo_ph).sin_cos();
    let beta = if (1..=4).contains(&p.lfo_lane_src[k]) {
        p.cb_lfo_skew[usize::from(p.lfo_lane_src[k] - 1)]
    } else {
        0.0
    };
    (
        c_raw + beta * (2.0 * c_raw * c_raw - 1.0),
        s_raw + beta * (2.0 * c_raw * s_raw),
    )
}

#[inline]
fn find_first_nonzero_frame(
    n: usize,
    x_l: Option<&[f64]>,
    x_r: Option<&[f64]>,
    p: &OpTResolvedParams,
) -> usize {
    let use_l = p.any_in_l.then_some(x_l).flatten();
    let use_r = p.any_in_r.then_some(x_r).flatten();
    match (use_l, use_r) {
        (None, None) => n,
        (Some(xl), None) => xl[..n].iter().position(|&v| v != 0.0).unwrap_or(n),
        (None, Some(xr)) => xr[..n].iter().position(|&v| v != 0.0).unwrap_or(n),
        (Some(xl), Some(xr)) => xl[..n]
            .iter()
            .zip(&xr[..n])
            .position(|(&a, &b)| a != 0.0 || b != 0.0)
            .unwrap_or(n),
    }
}

#[inline]
fn zero_prefix_if_overwrite(target: &mut OpTOutTarget<'_>, count: usize) {
    match target {
        OpTOutTarget::Stereo {
            out_l,
            out_r,
            add: false,
        } => {
            out_l[..count].fill(0.0);
            out_r[..count].fill(0.0);
        }
        OpTOutTarget::SingleChannel {
            out, add: false, ..
        } => {
            out[..count].fill(0.0);
        }
        _ => {}
    }
}

struct LoopDispatch<'a, 'b> {
    p: &'a OpTResolvedParams,
    x_l: Option<&'a [f64]>,
    x_r: Option<&'a [f64]>,
    sched: Option<&'a OpTModSchedule>,
    ws: &'b mut OpTForwardWorkspace,
    ring_cap: usize,
    ap_cap: usize,
    first_nz: usize,
    n: usize,
    target: OpTOutTarget<'b>,
}

/// Evaluates forward-only `Op-T` for one resolved quad into `target` with exact `0-ULP` parity
/// against `OpTQuadStepState`.
pub(crate) fn eval_op_t_quad_forward_into(
    p: &OpTResolvedParams,
    inputs: (Option<&[f64]>, Option<&[f64]>),
    n: usize,
    sched: Option<&OpTModSchedule>,
    ws: &mut OpTForwardWorkspace,
    mut target: OpTOutTarget<'_>,
) {
    if n == 0 {
        return;
    }
    let no_wet_needed = match &target {
        OpTOutTarget::Stereo { .. } => !p.any_wet_l && !p.any_wet_r,
        OpTOutTarget::SingleChannel {
            is_right: false, ..
        } => !p.any_wet_l && (p.zero_fb_psi || !p.any_wet_r),
        OpTOutTarget::SingleChannel { is_right: true, .. } => {
            !p.any_wet_r && (p.zero_fb_psi || !p.any_wet_l)
        }
    };
    if no_wet_needed {
        zero_prefix_if_overwrite(&mut target, n);
        return;
    }

    let (x_l, x_r) = inputs;
    let first_nz = find_first_nonzero_frame(n, x_l, x_r, p);
    if first_nz == n {
        zero_prefix_if_overwrite(&mut target, n);
        return;
    }
    if first_nz > 0 {
        zero_prefix_if_overwrite(&mut target, first_nz);
    }

    let (ring_cap, ap_cap) = ws.prepare_rings(p);
    let ctx = LoopDispatch {
        p,
        x_l,
        x_r,
        sched,
        ws,
        ring_cap,
        ap_cap,
        first_nz,
        n,
        target,
    };

    match (
        p.all_tau_const || sched.is_some(),
        p.zero_g_loop,
        p.has_any_ap,
    ) {
        (true, true, true) => eval_loop_specialized::<true, true, true>(ctx),
        (true, true, false) => eval_loop_specialized::<true, true, false>(ctx),
        (true, false, true) => eval_loop_specialized::<true, false, true>(ctx),
        (true, false, false) => eval_loop_specialized::<true, false, false>(ctx),
        (false, true, true) => eval_loop_specialized::<false, true, true>(ctx),
        (false, true, false) => eval_loop_specialized::<false, true, false>(ctx),
        (false, false, true) => eval_loop_specialized::<false, false, true>(ctx),
        (false, false, false) => eval_loop_specialized::<false, false, false>(ctx),
    }
}

#[inline(never)]
fn eval_loop_specialized<const FAST_MOD: bool, const ZERO_G: bool, const HAS_AP: bool>(
    mut ctx: LoopDispatch<'_, '_>,
) {
    let p = ctx.p;
    let ring_mask = ctx.ring_cap - 1;
    let ring = &mut ctx.ws.ring[..ctx.ring_cap];
    let ap_mask = ctx.ap_cap.saturating_sub(1);
    let ap_buf = &mut ctx.ws.ap_buf[..ctx.ap_cap];
    let sched_steps = ctx.sched.map(|s| s.steps.as_slice());

    let mut damp_state = [0.0_f64; 4];
    let mut dc_x_prev = [0.0_f64; 4];
    let mut dc_y_prev = [0.0_f64; 4];
    let mut eta_lpf_state = [0.0_f64; 4];
    let mut wet_raw_prev = [0.0_f64; 2];
    let mut wet_out_prev = [0.0_f64; 2];
    let one_m_eta = 1.0 - p.eta_lpf_pole;

    let ramp_active = p.ramp_rate_hz.abs() > 1.0e-6;
    let one_m_dp = 1.0 - p.damp_eff;
    let gain_scale = p.g_loop_eff * p.sigma_sat;
    let v_ceil = f64::from(TANK_MAX_V_CEIL_F32);
    let const_ha_mu_omt: [f64; 4] = core::array::from_fn(|k| {
        let mu = p.mu_const[k];
        p.half_alpha * mu * (1.0 - mu)
    });
    let const_omt: [f64; 4] = core::array::from_fn(|k| 1.0 - p.mu_const[k]);

    for t in ctx.first_nz..ctx.n {
        let mut r_win = [0.0_f64; 4];
        if FAST_MOD {
            let (dk_arr, mu_arr, ww_arr, use_pre_const) = if let Some(steps) = sched_steps {
                let s = &steps[t];
                (s.dk, s.mu, s.win_w, false)
            } else {
                (p.dk_const, p.mu_const, p.win_w_eff_const, true)
            };
            for k in 0..4 {
                let d_k = dk_arr[k];
                let s_m1 = ring[t.wrapping_add(1).wrapping_sub(d_k) & ring_mask][k];
                let s_0 = ring[t.wrapping_sub(d_k) & ring_mask][k];
                let s_1 = ring[t.wrapping_sub(d_k + 1) & ring_mask][k];
                let s_2 = ring[t.wrapping_sub(d_k + 2) & ring_mask][k];
                let mu = mu_arr[k];
                let omt = if use_pre_const {
                    const_omt[k]
                } else {
                    1.0 - mu
                };
                let y_lin = omt * s_0 + mu * s_1;
                let rr = if p.zero_half_alpha {
                    y_lin
                } else {
                    let y_curv = omt * (2.0 * s_0 - s_m1 - s_1) + mu * (2.0 * s_1 - s_0 - s_2);
                    let k_ha = if use_pre_const {
                        const_ha_mu_omt[k]
                    } else {
                        p.half_alpha * mu * omt
                    };
                    y_lin + k_ha * y_curv
                };
                r_win[k] = ww_arr[k] * rr;
            }
        } else {
            let tf = t as f64;
            for k in 0..4 {
                let (d_k, mu, ww) = if p.tau_const_lane[k] {
                    (p.dk_const[k], p.mu_const[k], p.win_w_eff_const[k])
                } else {
                    eval_lane_mod_at(p, tf, k, ramp_active)
                };
                let s_m1 = ring[t.wrapping_add(1).wrapping_sub(d_k) & ring_mask][k];
                let s_0 = ring[t.wrapping_sub(d_k) & ring_mask][k];
                let s_1 = ring[t.wrapping_sub(d_k + 1) & ring_mask][k];
                let s_2 = ring[t.wrapping_sub(d_k + 2) & ring_mask][k];
                let omt = 1.0 - mu;
                let y_lin = omt * s_0 + mu * s_1;
                let rr = if p.zero_half_alpha {
                    y_lin
                } else {
                    let y_curv = omt * (2.0 * s_0 - s_m1 - s_1) + mu * (2.0 * s_1 - s_0 - s_2);
                    y_lin + p.half_alpha * mu * omt * y_curv
                };
                r_win[k] = ww * rr;
            }
        }

        let x1 = apply_so4_even_f64(r_win, p.c_scat, p.s_scat);
        let y1 = if HAS_AP {
            let mut y_ap = [0.0_f64; 4];
            let mut ap_w = [0.0_f64; 4];
            for k in 0..4 {
                let d_ap = p.ap_delays[k];
                if d_ap > 0 {
                    let del = ap_buf[t.wrapping_sub(d_ap) & ap_mask][k];
                    let g_ap = p.ap_g_eff[k];
                    let v_ap = x1[k] - g_ap * del;
                    ap_w[k] = v_ap;
                    y_ap[k] = del + g_ap * v_ap;
                } else {
                    y_ap[k] = x1[k];
                }
            }
            ap_buf[t & ap_mask] = ap_w;
            y_ap
        } else {
            x1
        };
        let v_read = apply_so4_odd_f64(y1, p.c_scat, p.s_scat);

        let fb_core = if ZERO_G {
            [0.0_f64; 4]
        } else {
            let mut v_loop = [0.0_f64; 4];
            for k in 0..4 {
                let v = (v_read[k] * p.inv_sigma_23).clamp(-1.0, 1.0);
                let cubic = v * (1.5 - 0.5 * v * v);
                v_loop[k] = (gain_scale * cubic).clamp(-v_ceil, v_ceil);
            }
            let rg = [
                p.cos_psi * v_loop[0] - p.sin_psi * v_loop[1],
                p.sin_psi * v_loop[0] + p.cos_psi * v_loop[1],
                p.cos_psi * v_loop[2] - p.sin_psi * v_loop[3],
                p.sin_psi * v_loop[2] + p.cos_psi * v_loop[3],
            ];
            let hs = 0.5 * (rg[0] + rg[1] + rg[2] + rg[3]);
            let mut mfb = if p.m_fb_alpha >= 1.0 {
                core::array::from_fn(|k| rg[k] - hs)
            } else {
                let rot = [
                    p.m_fb_cos_beta * rg[0] - p.m_fb_sin_beta * rg[1],
                    p.m_fb_sin_beta * rg[0] + p.m_fb_cos_beta * rg[1],
                    p.m_fb_cos_beta * rg[2] - p.m_fb_sin_beta * rg[3],
                    p.m_fb_sin_beta * rg[2] + p.m_fb_cos_beta * rg[3],
                ];
                let om_a = 1.0 - p.m_fb_alpha;
                core::array::from_fn(|k| p.m_fb_alpha * (rg[k] - hs) + om_a * rot[k])
            };
            if p.eta_even != 0.0 {
                for k in 0..4 {
                    let abs_v = v_loop[k].abs();
                    let lpf_n = one_m_eta * abs_v + p.eta_lpf_pole * eta_lpf_state[k];
                    eta_lpf_state[k] = lpf_n;
                    mfb[k] += p.eta_even * (abs_v - lpf_n);
                }
            }
            mfb
        };

        let xl_t = ctx.x_l.map_or(0.0, |s| s[t]);
        let xr_t = ctx.x_r.map_or(0.0, |s| s[t]);
        let xq = [xl_t, xr_t, xl_t, xr_t];
        let half_r_win = if !p.zero_freeze && p.freeze_ortho_mix != 0.0 {
            0.5 * (r_win[0] + r_win[1] + r_win[2] + r_win[3])
        } else {
            0.0
        };
        let mut wr_t = [0.0_f64; 4];
        for k in 0..4 {
            let fb = fb_core[k] + p.input_gains[k] * xq[k];
            let vd = if p.zero_damp {
                fb
            } else {
                let v_d = one_m_dp * fb + p.damp_eff * damp_state[k];
                damp_state[k] = v_d;
                v_d
            };
            let ydc = p.alpha_loop_dc * (vd - dc_x_prev[k]) + p.r_dc_eff * dc_y_prev[k];
            dc_x_prev[k] = vd;
            dc_y_prev[k] = ydc;
            wr_t[k] = if p.zero_freeze {
                ydc
            } else {
                let r_hold = r_win[k] - p.freeze_ortho_mix * half_r_win;
                p.taper * ydc + p.mu_freeze * r_hold
            };
        }
        ring[t & ring_mask] = wr_t;

        let (c_lfo, s_lfo) = if p.am_depth != 0.0 {
            let tf = t as f64;
            let mut cl = [1.0_f64; 4];
            let mut sl = [0.0_f64; 4];
            for k in 0..4 {
                (cl[k], sl[k]) = eval_lane_lfo_cs(p, tf, k);
            }
            (cl, sl)
        } else {
            ([1.0_f64; 4], [0.0_f64; 4])
        };

        match ctx.target {
            OpTOutTarget::Stereo {
                ref mut out_l,
                ref mut out_r,
                add,
            } => {
                let mut wl_sum = 0.0_f64;
                let mut wr_sum = 0.0_f64;
                for k in 0..4 {
                    let am_l = 1.0 + p.am_depth * c_lfo[k];
                    let am_r = 1.0 + p.am_depth * s_lfo[k];
                    wl_sum += (p.m_tap[k] * p.wet_tap_l[k] * am_l) * v_read[k];
                    wr_sum += (p.m_tap[k] * p.wet_tap_r[k] * am_r) * v_read[k];
                }
                let (wl_raw, wr_raw) = if p.zero_fb_psi {
                    (wl_sum, wr_sum)
                } else {
                    (
                        p.cos_psi * wl_sum - p.sin_psi * wr_sum,
                        p.sin_psi * wl_sum + p.cos_psi * wr_sum,
                    )
                };
                let yl =
                    p.alpha_wet_dc * (wl_raw - wet_raw_prev[0]) + p.wet_dc_pole * wet_out_prev[0];
                let yr =
                    p.alpha_wet_dc * (wr_raw - wet_raw_prev[1]) + p.wet_dc_pole * wet_out_prev[1];
                wet_raw_prev = [wl_raw, wr_raw];
                wet_out_prev = [yl, yr];
                if add {
                    out_l[t] += yl;
                    out_r[t] += yr;
                } else {
                    out_l[t] = yl;
                    out_r[t] = yr;
                }
            }
            OpTOutTarget::SingleChannel {
                ref mut out,
                is_right: false,
                add,
            } => {
                let mut wl_sum = 0.0_f64;
                for k in 0..4 {
                    let am_l = 1.0 + p.am_depth * c_lfo[k];
                    wl_sum += (p.m_tap[k] * p.wet_tap_l[k] * am_l) * v_read[k];
                }
                let wl_raw = if p.zero_fb_psi {
                    wl_sum
                } else {
                    let mut wr_sum = 0.0_f64;
                    for k in 0..4 {
                        let am_r = 1.0 + p.am_depth * s_lfo[k];
                        wr_sum += (p.m_tap[k] * p.wet_tap_r[k] * am_r) * v_read[k];
                    }
                    p.cos_psi * wl_sum - p.sin_psi * wr_sum
                };
                let yl =
                    p.alpha_wet_dc * (wl_raw - wet_raw_prev[0]) + p.wet_dc_pole * wet_out_prev[0];
                wet_raw_prev[0] = wl_raw;
                wet_out_prev[0] = yl;
                if add {
                    out[t] += yl;
                } else {
                    out[t] = yl;
                }
            }
            OpTOutTarget::SingleChannel {
                ref mut out,
                is_right: true,
                add,
            } => {
                let mut wr_sum = 0.0_f64;
                for k in 0..4 {
                    let am_r = 1.0 + p.am_depth * s_lfo[k];
                    wr_sum += (p.m_tap[k] * p.wet_tap_r[k] * am_r) * v_read[k];
                }
                let wr_raw = if p.zero_fb_psi {
                    wr_sum
                } else {
                    let mut wl_sum = 0.0_f64;
                    for k in 0..4 {
                        let am_l = 1.0 + p.am_depth * c_lfo[k];
                        wl_sum += (p.m_tap[k] * p.wet_tap_l[k] * am_l) * v_read[k];
                    }
                    p.sin_psi * wl_sum + p.cos_psi * wr_sum
                };
                let yr =
                    p.alpha_wet_dc * (wr_raw - wet_raw_prev[1]) + p.wet_dc_pole * wet_out_prev[1];
                wet_raw_prev[1] = wr_raw;
                wet_out_prev[1] = yr;
                if add {
                    out[t] += yr;
                } else {
                    out[t] = yr;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::OpTCbLfoContext;
    use super::super::OpTQuadStepState;
    use super::*;
    use crate::solver::model::TransportQuadF64;

    fn assert_bit_or_zero_equiv(a: &[f64], b: &[f64], label: &str) {
        assert_eq!(a.len(), b.len());
        for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
            assert!(
                (x - y).abs() == 0.0,
                "{label} sample {i} mismatch: fast={x} ref={y} diff={}",
                (x - y).abs()
            );
        }
    }

    #[test]
    fn test_fast_forward_matches_step_state_0ulp_across_regimes() {
        let n = 512_usize;
        let sr = 48_000.0_f64;
        let mut x_l = vec![0.0_f64; n];
        let mut x_r = vec![0.0_f64; n];
        for t in 37..n {
            let tf = t as f64;
            x_l[t] = 0.45 * (tf * 0.13).sin();
            x_r[t] = -0.35 * (tf * 0.19).cos();
        }
        let zeros = vec![0.0_f64; n];
        let dc_5hz = f64::from(dnam_vm::math::DC_BLOCKER_5HZ_48K_F32);
        let cb_lfo = OpTCbLfoContext {
            lfo_base_hz: [2.1, 3.7, 5.4, 7.9],
            lfo_skew: [0.35, -0.45, 0.25, -0.30],
            ctrl_stride_frames: 16,
        };

        let configs = [
            (
                "static_g_loop_ap",
                TransportQuadF64 {
                    delay_samples: [19.5, 29.25, 37.75, 43.125],
                    g_loop: -0.78,
                    damp_pole: 0.25,
                    input_gains: [0.6, -0.4, 0.35, -0.25],
                    wet_tap_l: [0.7, 0.2, -0.4, 0.15],
                    wet_tap_r: [-0.15, 0.65, 0.25, -0.35],
                    allpass_delays: [3, 5, 7, 11],
                    allpass_g: [0.25, -0.20, 0.30, -0.15],
                    fb_psi: 0.31,
                    scat_psi: 0.35,
                    ..Default::default()
                },
            ),
            (
                "lfo_inactive_depth_zero_nonzero_rate",
                TransportQuadF64 {
                    delay_samples: [11.2, 17.4, 23.6, 31.8],
                    g_loop: 0.0,
                    lfo_rate_hz: 4.5,
                    lfo_depths: [0.0; 4],
                    ramp_rate_hz: 12.0,
                    ramp_spans_samples: [0.0; 4],
                    window_depth: 0.0,
                    input_gains: [0.5, 0.4, -0.3, 0.2],
                    wet_tap_l: [0.4, -0.3, 0.2, 0.1],
                    wet_tap_r: [-0.2, 0.5, 0.3, -0.4],
                    ..Default::default()
                },
            ),
            (
                "full_mod_bound_lfo_ramp_freeze",
                TransportQuadF64 {
                    delay_samples: [7.3, 9.7, 13.2, 17.6],
                    ramp_spans_samples: [2.5, 4.1, 1.8, 3.2],
                    g_loop: -0.72,
                    r_dc: 0.985,
                    damp_pole: 0.30,
                    lfo_rate_hz: 3.5,
                    lfo_rate_ratio: [1.0, 0.55, 1.35, 0.75],
                    lfo_lane_src_packed: 0x4301,
                    ramp_rate_hz: -14.25,
                    lfo_depths: [1.6, 0.0, 2.2, 1.1],
                    input_gains: [0.55, 0.42, -0.38, 0.27],
                    wet_tap_l: [0.65, 0.22, -0.45, 0.18],
                    wet_tap_r: [0.14, -0.58, 0.26, 0.41],
                    allpass_g: [0.35, -0.25, 0.40, -0.30],
                    allpass_delays: [3, 5, 7, 11],
                    lfo_phase_off_q16: [0, 16_384, 32_768, 49_152],
                    ramp_phase_off_q16: [0, 32_768, 16_384, 49_152],
                    fb_psi: 0.38,
                    sigma_knee: 0.60,
                    freeze_mix: 0.25,
                    window_depth: 0.40,
                    scat_psi: 0.32,
                    ..Default::default()
                },
            ),
            (
                "v4_ext_m_tap_am_m_fb_shimmer_freeze_ortho",
                TransportQuadF64 {
                    delay_samples: [8.4, 11.7, 15.2, 19.6],
                    ramp_spans_samples: [1.5, 2.2, 1.8, 2.5],
                    g_loop: -0.76,
                    r_dc: 0.985,
                    damp_pole: 0.30,
                    lfo_rate_hz: 3.8,
                    lfo_rate_ratio: [1.0, 1.0, 0.85, 1.25],
                    lfo_lane_src_packed: 0x0021,
                    ramp_rate_hz: 12.0,
                    lfo_depths: [0.0; 4],
                    input_gains: [0.55, -0.42, 0.38, -0.27],
                    wet_tap_l: [0.65, 0.22, -0.45, 0.18],
                    wet_tap_r: [0.14, -0.58, 0.26, 0.41],
                    allpass_g: [0.30, -0.22, 0.35, -0.28],
                    allpass_delays: [3, 5, 7, 11],
                    fb_psi: 0.34,
                    sigma_knee: 0.55,
                    freeze_mix: 0.35,
                    window_depth: 0.30,
                    scat_psi: 0.29,
                    m_tap: [0.85, 0.62, 0.91, 0.48],
                    m_fb_alpha: 0.58,
                    m_fb_beta: -1.65,
                    am_depth: -0.65,
                    eta_even: -0.32,
                    freeze_ortho_mix: 0.72,
                    ..Default::default()
                },
            ),
        ];

        let mut ws = OpTForwardWorkspace::default();
        let mut sched = OpTModSchedule::default();
        for (name, tq) in configs {
            let p = OpTResolvedParams::from_quad_with_os_and_cb(
                &tq,
                sr,
                n,
                dc_5hz,
                (0, [0.0; 4], &cb_lfo),
            );
            // Reference via OpTQuadStepState
            let mut ref_st = OpTQuadStepState::new(p, n, false);
            let mut ref_l = Vec::with_capacity(n);
            let mut ref_r = Vec::with_capacity(n);
            for t in 0..n {
                let top = ref_st.step_top_of_frame_read();
                let (yl, yr) = ref_st.step_end_of_frame_write(&top, x_l[t], x_r[t]);
                ref_l.push(yl);
                ref_r.push(yr);
            }

            // Direct fast forward
            let mut fast_l = vec![0.0_f64; n];
            let mut fast_r = vec![0.0_f64; n];
            eval_op_t_quad_forward_into(
                &p,
                (Some(&x_l), Some(&x_r)),
                n,
                None,
                &mut ws,
                OpTOutTarget::Stereo {
                    out_l: &mut fast_l,
                    out_r: &mut fast_r,
                    add: false,
                },
            );
            assert_bit_or_zero_equiv(&fast_l, &ref_l, &format!("{name} stereo L"));
            assert_bit_or_zero_equiv(&fast_r, &ref_r, &format!("{name} stereo R"));

            // With OpTModSchedule
            sched.build_into(&p, n);
            let mut sched_l = vec![0.0_f64; n];
            let mut sched_r = vec![0.0_f64; n];
            eval_op_t_quad_forward_into(
                &p,
                (Some(&x_l), Some(&x_r)),
                n,
                Some(&sched),
                &mut ws,
                OpTOutTarget::Stereo {
                    out_l: &mut sched_l,
                    out_r: &mut sched_r,
                    add: false,
                },
            );
            assert_bit_or_zero_equiv(&sched_l, &ref_l, &format!("{name} sched L"));
            assert_bit_or_zero_equiv(&sched_r, &ref_r, &format!("{name} sched R"));

            // Single-channel input (x_r = 0) LeftOnly and (x_l = 0) RightOnly
            let mut ref_s_st = OpTQuadStepState::new(p, n, false);
            let mut ref_sl = Vec::with_capacity(n);
            for t in 0..n {
                let top = ref_s_st.step_top_of_frame_read();
                let (yl, _) = ref_s_st.step_end_of_frame_write(&top, x_l[t], zeros[t]);
                ref_sl.push(yl);
            }
            let mut fast_sl = vec![0.0_f64; n];
            eval_op_t_quad_forward_into(
                &p,
                (Some(&x_l), None),
                n,
                Some(&sched),
                &mut ws,
                OpTOutTarget::SingleChannel {
                    out: &mut fast_sl,
                    is_right: false,
                    add: false,
                },
            );
            assert_bit_or_zero_equiv(&fast_sl, &ref_sl, &format!("{name} single L"));

            let mut ref_r_st = OpTQuadStepState::new(p, n, false);
            let mut ref_sr = Vec::with_capacity(n);
            for t in 0..n {
                let top = ref_r_st.step_top_of_frame_read();
                let (_, yr) = ref_r_st.step_end_of_frame_write(&top, zeros[t], x_r[t]);
                ref_sr.push(yr);
            }
            let mut fast_sr = vec![0.0_f64; n];
            eval_op_t_quad_forward_into(
                &p,
                (None, Some(&x_r)),
                n,
                Some(&sched),
                &mut ws,
                OpTOutTarget::SingleChannel {
                    out: &mut fast_sr,
                    is_right: true,
                    add: false,
                },
            );
            assert_bit_or_zero_equiv(&fast_sr, &ref_sr, &format!("{name} single R"));
        }
    }
}
