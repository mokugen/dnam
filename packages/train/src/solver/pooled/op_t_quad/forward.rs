//! Exact frame-stepped `Op-T` `TransportQuad` forward evaluator with ZOH pole/delay scaling,
//! time-varying LFO + grain-ramp `tau(t)` modulation, Hermite-Hann diagonal windowing, fused
//! `SO(4)` + Schroeder allpass diffusion, pitch-down `g_loop_eff`, cubic `sigma_sat`, Givens
//! rotation, Householder mixing, loop damping, loop DC blocking, `freeze_mix` recirculation,
//! and 5 Hz stereo wet DC blocking (`ref[dsp.op-t.reader.catmull-rom]`).

pub(crate) mod fast;
mod resolve;

use core::f64::consts::TAU;

use dnam_kernels::TANK_MAX_V_CEIL_F32;

use crate::control::stability::MIN_DELAY_CROSSBAR_SAMP;

use super::{
    apply_so4_even_f64, apply_so4_odd_f64, blend_catmull_rom_with_derivs, cubic_soft_sat_and_deriv,
};
pub(crate) use fast::{
    OpTForwardWorkspace, OpTModSchedule, OpTOutTarget, eval_op_t_quad_forward_into,
};
pub(crate) use resolve::OpTResolvedParams;

/// Top-of-Frame per-quad read outputs and cached modulation geometry for exact BPTT.
#[derive(Clone, Copy, Default)]
pub(crate) struct OpTTopRead {
    pub v_read: [f64; 4],
    pub cb_v_read: [f64; 4],
    pub r_win: [f64; 4],
    pub cb_r_win: [f64; 4],
    pub x1: [f64; 4],
    pub cb_x1: [f64; 4],
    pub r_raw: [f64; 4],
    pub cb_r_raw: [f64; 4],
    pub ap_delayed: [f64; 4],
    pub ap_v: [f64; 4],
    pub d_int: [usize; 4],
    pub cb_d_int: [usize; 4],
    pub mu_frac: [f64; 4],
    pub cb_mu_frac: [f64; 4],
    pub d_tau_vread: [f64; 4],
    pub cb_d_tau_vread: [f64; 4],
    pub d_half_v: [f64; 4],
    pub cb_d_half_v: [f64; 4],
    pub tau_open: [bool; 4],
    pub cb_tau_open: [bool; 4],
    pub win_w: [f64; 4],
    pub h_win: [f64; 4],
    pub mu_win: [f64; 4],
    pub click_guard_raw: [f64; 4],
    pub du_dphi_tri: [f64; 4],
    pub dh_du_tri: [f64; 4],
    pub s_lfo: [f64; 4],
    pub c_lfo: [f64; 4],
    pub s_lfo_raw: [f64; 4],
    pub c_lfo_raw: [f64; 4],
    pub phi_ramp: [f64; 4],
}

#[derive(Clone, Copy, Default)]
pub(crate) struct OpTEndFrameTrace {
    pub top: OpTTopRead,
    pub v_loop: [f64; 4],
    pub d_loop_dv: [f64; 4],
    pub d_loop_dg_eff: [f64; 4],
    pub d_loop_dsigma: [f64; 4],
    pub eta_lpf_next: [f64; 4],
    pub v_fb: [f64; 4],
    pub v_damp: [f64; 4],
    pub y_dc: [f64; 4],
    pub wl_sum: f64,
    pub wr_sum: f64,
}

/// Compact scalar checkpoint enabling exact chunked-BPTT replay of [`OpTQuadStepState`]
/// without storing monolithic per-frame [`OpTEndFrameTrace`] tapes across chunks.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct OpTQuadChunkCheckpoint {
    pub damp_state: [f64; 4],
    pub dc_x_prev: [f64; 4],
    pub dc_y_prev: [f64; 4],
    pub eta_lpf_state: [f64; 4],
    pub wet_raw_prev: [f64; 2],
    pub wet_out_prev: [f64; 2],
    pub last_wet_sums: [f64; 2],
    pub t_idx: usize,
}

/// Maximum `w_ring` tail frames retained across warm-state window boundaries (`Op-T` carry).
const MAX_OP_T_CARRY_RING_FRAMES: usize = 16_384;
/// Maximum `ap_buf` tail frames retained across warm-state window boundaries (`Op-T` allpass carry).
const MAX_OP_T_CARRY_AP_FRAMES: usize = 2_048;

/// Cross-window warm-state carry snapshot for [`OpTQuadStepState`], preserving scalar filter
/// states, trailing delay/allpass ring histories, and continuous LFO phase frame offset while
/// keeping per-window `t_idx` anchored at `0..n` for exact chunked BPTT alignment.
#[derive(Clone, Debug, Default)]
pub(crate) struct OpTQuadWindowCarry {
    pub scalar: OpTQuadChunkCheckpoint,
    pub carry_w_ring: Vec<[f64; 4]>,
    pub carry_ap_buf: Vec<[f64; 4]>,
    pub elapsed_frames: usize,
}

/// Stateful per-quad streaming evaluator used both in standalone batch calls and inside
/// frame-coupled chunked-BPTT execution.
pub(crate) struct OpTQuadStepState {
    pub p: OpTResolvedParams,
    pub w_ring: Vec<[f64; 4]>,
    pub ap_buf: Vec<[f64; 4]>,
    pub carry_w_ring: Vec<[f64; 4]>,
    pub carry_ap_buf: Vec<[f64; 4]>,
    pub phase_frame_offset: usize,
    pub damp_state: [f64; 4],
    pub dc_x_prev: [f64; 4],
    pub dc_y_prev: [f64; 4],
    pub eta_lpf_state: [f64; 4],
    pub wet_raw_prev: [f64; 2],
    pub wet_out_prev: [f64; 2],
    pub last_wet_sums: [f64; 2],
    pub frames: Vec<OpTEndFrameTrace>,
    pub frame_offset: usize,
    pub prev_v_damp_before_chunk: [f64; 4],
    pub prev_y_dc_before_chunk: [f64; 4],
    pub t_idx: usize,
}

impl OpTQuadStepState {
    pub(crate) fn new(p: OpTResolvedParams, n_frames: usize, record_trace: bool) -> Self {
        Self {
            p,
            w_ring: Vec::with_capacity(n_frames),
            ap_buf: Vec::with_capacity(n_frames),
            carry_w_ring: Vec::new(),
            carry_ap_buf: Vec::new(),
            phase_frame_offset: 0,
            damp_state: [0.0; 4],
            dc_x_prev: [0.0; 4],
            dc_y_prev: [0.0; 4],
            eta_lpf_state: [0.0; 4],
            wet_raw_prev: [0.0; 2],
            wet_out_prev: [0.0; 2],
            last_wet_sums: [0.0; 2],
            frames: if record_trace {
                Vec::with_capacity(n_frames)
            } else {
                Vec::new()
            },
            frame_offset: 0,
            prev_v_damp_before_chunk: [0.0; 4],
            prev_y_dc_before_chunk: [0.0; 4],
            t_idx: 0,
        }
    }

    pub(crate) fn capture_window_carry(&self) -> OpTQuadWindowCarry {
        let take_tail = |prev: &[[f64; 4]], cur: &[[f64; 4]], cap: usize| -> Vec<[f64; 4]> {
            let total = prev.len() + cur.len();
            let keep = total.min(cap);
            let skip = total - keep;
            let mut out = Vec::with_capacity(keep);
            if skip < prev.len() {
                out.extend_from_slice(&prev[skip..]);
                out.extend_from_slice(cur);
            } else {
                let cur_skip = skip - prev.len();
                out.extend_from_slice(&cur[cur_skip..]);
            }
            out
        };
        OpTQuadWindowCarry {
            scalar: self.capture_checkpoint(),
            carry_w_ring: take_tail(&self.carry_w_ring, &self.w_ring, MAX_OP_T_CARRY_RING_FRAMES),
            carry_ap_buf: take_tail(&self.carry_ap_buf, &self.ap_buf, MAX_OP_T_CARRY_AP_FRAMES),
            elapsed_frames: self.phase_frame_offset.saturating_add(self.t_idx),
        }
    }

    pub(crate) fn restore_window_carry(&mut self, carry: &OpTQuadWindowCarry) {
        self.w_ring.clear();
        self.ap_buf.clear();
        self.carry_w_ring = carry.carry_w_ring.clone();
        self.carry_ap_buf = carry.carry_ap_buf.clone();
        self.phase_frame_offset = carry.elapsed_frames;
        self.damp_state = carry.scalar.damp_state;
        self.dc_x_prev = carry.scalar.dc_x_prev;
        self.dc_y_prev = carry.scalar.dc_y_prev;
        self.eta_lpf_state = carry.scalar.eta_lpf_state;
        self.wet_raw_prev = carry.scalar.wet_raw_prev;
        self.wet_out_prev = carry.scalar.wet_out_prev;
        self.last_wet_sums = carry.scalar.last_wet_sums;
        self.t_idx = 0;
        self.frame_offset = 0;
        self.prev_v_damp_before_chunk = carry.scalar.damp_state;
        self.prev_y_dc_before_chunk = carry.scalar.dc_y_prev;
        self.frames.clear();
    }

    #[inline]
    pub(crate) fn capture_checkpoint(&self) -> OpTQuadChunkCheckpoint {
        OpTQuadChunkCheckpoint {
            damp_state: self.damp_state,
            dc_x_prev: self.dc_x_prev,
            dc_y_prev: self.dc_y_prev,
            eta_lpf_state: self.eta_lpf_state,
            wet_raw_prev: self.wet_raw_prev,
            wet_out_prev: self.wet_out_prev,
            last_wet_sums: self.last_wet_sums,
            t_idx: self.t_idx,
        }
    }

    pub(crate) fn restore_for_chunk_replay(
        &mut self,
        ckpt: &OpTQuadChunkCheckpoint,
        chunk_len: usize,
    ) {
        self.w_ring.truncate(ckpt.t_idx);
        self.ap_buf.truncate(ckpt.t_idx);
        self.damp_state = ckpt.damp_state;
        self.dc_x_prev = ckpt.dc_x_prev;
        self.dc_y_prev = ckpt.dc_y_prev;
        self.eta_lpf_state = ckpt.eta_lpf_state;
        self.wet_raw_prev = ckpt.wet_raw_prev;
        self.wet_out_prev = ckpt.wet_out_prev;
        self.last_wet_sums = ckpt.last_wet_sums;
        self.t_idx = ckpt.t_idx;
        self.frame_offset = ckpt.t_idx;
        self.prev_v_damp_before_chunk = ckpt.damp_state;
        self.prev_y_dc_before_chunk = ckpt.dc_y_prev;
        self.frames.clear();
        if self.frames.capacity() < chunk_len {
            self.frames.reserve(chunk_len - self.frames.capacity());
        }
    }

    #[inline]
    pub(crate) fn frame_at(&self, t: usize) -> &OpTEndFrameTrace {
        &self.frames[t - self.frame_offset]
    }

    #[inline]
    pub(crate) fn prev_v_damp_at(&self, t: usize, k: usize) -> f64 {
        if t == self.frame_offset {
            self.prev_v_damp_before_chunk[k]
        } else if t == 0 {
            0.0
        } else {
            self.frames[t - 1 - self.frame_offset].v_damp[k]
        }
    }

    #[inline]
    pub(crate) fn prev_y_dc_at(&self, t: usize, k: usize) -> f64 {
        if t == self.frame_offset {
            self.prev_y_dc_before_chunk[k]
        } else if t == 0 {
            0.0
        } else {
            self.frames[t - 1 - self.frame_offset].y_dc[k]
        }
    }

    #[inline]
    fn read_w_ring_delayed(&self, t: usize, delay: usize, k: usize) -> f64 {
        if t >= delay {
            let idx = t - delay;
            if idx < self.w_ring.len() {
                self.w_ring[idx][k]
            } else {
                0.0
            }
        } else {
            let back = delay - t;
            if back <= self.carry_w_ring.len() {
                self.carry_w_ring[self.carry_w_ring.len() - back][k]
            } else {
                0.0
            }
        }
    }

    #[inline]
    fn read_ap_buf_delayed(&self, t: usize, delay: usize, k: usize) -> f64 {
        if t >= delay {
            let idx = t - delay;
            if idx < self.ap_buf.len() {
                self.ap_buf[idx][k]
            } else {
                0.0
            }
        } else {
            let back = delay - t;
            if back <= self.carry_ap_buf.len() {
                self.carry_ap_buf[self.carry_ap_buf.len() - back][k]
            } else {
                0.0
            }
        }
    }

    #[inline]
    fn read_ring_catmull_rom(
        &self,
        t: usize,
        k: usize,
        tau: f64,
        half_alpha: f64,
    ) -> (usize, f64, f64, f64, f64) {
        let dk = (tau.floor() as usize).max(MIN_DELAY_CROSSBAR_SAMP as usize);
        let mu_frac = (tau - (dk as f64)).clamp(0.0, 1.0);
        let omt = 1.0 - mu_frac;
        let s_m1 = self.read_w_ring_delayed(t + 1, dk, k);
        let s_0 = self.read_w_ring_delayed(t, dk, k);
        let s_1 = self.read_w_ring_delayed(t, dk + 1, k);
        let s_2 = self.read_w_ring_delayed(t, dk + 2, k);
        let (rr, d_mu, _) = blend_catmull_rom_with_derivs(s_m1, s_0, s_1, s_2, mu_frac, half_alpha);
        let y_curv = omt * (2.0 * s_0 - s_m1 - s_1) + mu_frac * (2.0 * s_1 - s_0 - s_2);
        (dk, mu_frac, rr, d_mu, mu_frac * omt * y_curv)
    }

    pub(crate) fn step_top_of_frame_read(&self) -> OpTTopRead {
        let t = self.t_idx;
        let tf = (self.phase_frame_offset + t) as f64;
        let p = &self.p;
        let mut tr = OpTTopRead::default();
        let ramp_active = p.ramp_rate_hz.abs() > 1.0e-6;

        for k in 0..4 {
            let (s_lfo, c_lfo, s_lfo_raw, c_lfo_raw) = if p.lfo_lane_static[k] {
                (
                    p.s_lfo_const[k],
                    p.c_lfo_const[k],
                    p.s_lfo_raw_const[k],
                    p.c_lfo_raw_const[k],
                )
            } else {
                let lfo_ph = (tf + p.cb_phase_lead_frames[k]) * p.lfo_lane_hz[k] / p.sr
                    + f64::from(p.lfo_phase_off_q16[k]) / 65_536.0;
                let (s_raw, c_raw) = (TAU * lfo_ph).sin_cos();
                let beta = if (1..=4).contains(&p.lfo_lane_src[k]) {
                    p.cb_lfo_skew[usize::from(p.lfo_lane_src[k] - 1)]
                } else {
                    0.0
                };
                let s_skewed = s_raw + beta * (2.0 * c_raw * s_raw);
                let c_skewed = c_raw + beta * (2.0 * c_raw * c_raw - 1.0);
                (s_skewed, c_skewed, s_raw, c_raw)
            };
            let (phi_ramp, h_win, dh_du, du_dphi, cg_raw, mu_win, win_w) = if p.ramp_static {
                (
                    p.phi_ramp_const[k],
                    p.h_win_const[k],
                    p.dh_du_const[k],
                    p.du_dphi_const[k],
                    p.click_guard_raw_const[k],
                    p.mu_win_const[k],
                    p.win_w_const[k],
                )
            } else {
                let phi_r = (tf * p.ramp_rate_hz / p.sr
                    + f64::from(p.ramp_phase_off_q16[k]) / 65_536.0)
                    .rem_euclid(1.0);
                let (u_tri, du_d) = if phi_r <= 0.5 {
                    (2.0 * phi_r, 2.0)
                } else {
                    (2.0 * (1.0 - phi_r), -2.0)
                };
                let hw = u_tri * u_tri * (3.0 - 2.0 * u_tri);
                let dhw = 6.0 * u_tri * (1.0 - u_tri);
                let abs_span = if ramp_active {
                    p.span_tap[k].abs()
                } else {
                    0.0
                };
                let cg_r = (abs_span - 0.25) * 4.0;
                let cg = cg_r.clamp(0.0, 1.0);
                let mu_w = p.window_depth.max(cg);
                let ww = (1.0 - mu_w) + mu_w * hw;
                (phi_r, hw, dhw, du_d, cg_r, mu_w, ww)
            };
            let tau_raw = p.d_eff[k] + p.lfo_d_eff[k] * s_lfo + p.span_tap[k] * (phi_ramp - 0.5);
            let (tau_prim, prim_open) = if p.sub_d_os_in_v_read {
                let tp_raw = tau_raw - p.d_os_tap[k];
                let tp = tp_raw.clamp(MIN_DELAY_CROSSBAR_SAMP, p.max_tau);
                (tp, tp_raw > MIN_DELAY_CROSSBAR_SAMP && tp_raw < p.max_tau)
            } else {
                let tp = tau_raw.clamp(MIN_DELAY_CROSSBAR_SAMP, p.max_tau);
                (tp, tau_raw > MIN_DELAY_CROSSBAR_SAMP && tau_raw < p.max_tau)
            };
            let (dk, mu_frac, rr, d_mu, d_half_v) =
                self.read_ring_catmull_rom(t, k, tau_prim, p.half_alpha);

            tr.r_raw[k] = rr;
            tr.r_win[k] = win_w * rr;
            tr.d_int[k] = dk;
            tr.mu_frac[k] = mu_frac;
            tr.d_tau_vread[k] = d_mu;
            tr.d_half_v[k] = d_half_v;
            tr.tau_open[k] = prim_open;

            if p.need_dual {
                let tcb_raw = tau_raw - p.d_os_tap[k];
                let tcb = tcb_raw.clamp(MIN_DELAY_CROSSBAR_SAMP, p.max_tau);
                let (cb_dk, cb_mu, cb_rr, cb_dmu, cb_dhalf) =
                    self.read_ring_catmull_rom(t, k, tcb, p.half_alpha);
                tr.cb_r_raw[k] = cb_rr;
                tr.cb_r_win[k] = win_w * cb_rr;
                tr.cb_d_int[k] = cb_dk;
                tr.cb_mu_frac[k] = cb_mu;
                tr.cb_d_tau_vread[k] = cb_dmu;
                tr.cb_d_half_v[k] = cb_dhalf;
                tr.cb_tau_open[k] = tcb_raw > MIN_DELAY_CROSSBAR_SAMP && tcb_raw < p.max_tau;
            }

            tr.win_w[k] = win_w;
            tr.h_win[k] = h_win;
            tr.mu_win[k] = mu_win;
            tr.click_guard_raw[k] = cg_raw;
            tr.du_dphi_tri[k] = du_dphi;
            tr.dh_du_tri[k] = dh_du;
            tr.s_lfo[k] = s_lfo;
            tr.c_lfo[k] = c_lfo;
            tr.s_lfo_raw[k] = s_lfo_raw;
            tr.c_lfo_raw[k] = c_lfo_raw;
            tr.phi_ramp[k] = phi_ramp;
        }

        let x1 = apply_so4_even_f64(tr.r_win, p.c_scat, p.s_scat);
        tr.x1 = x1;
        let mut y1 = [0.0_f64; 4];
        for k in 0..4 {
            let d_ap = p.ap_delays[k];
            if d_ap > 0 {
                let del = self.read_ap_buf_delayed(t, d_ap, k);
                let g_ap = p.ap_g_eff[k];
                let v_ap = x1[k] - g_ap * del;
                tr.ap_delayed[k] = del;
                tr.ap_v[k] = v_ap;
                y1[k] = del + g_ap * v_ap;
            } else {
                y1[k] = x1[k];
            }
        }
        tr.v_read = apply_so4_odd_f64(y1, p.c_scat, p.s_scat);
        if p.need_dual {
            let cb_x1 = apply_so4_even_f64(tr.cb_r_win, p.c_scat, p.s_scat);
            tr.cb_x1 = cb_x1;
            tr.cb_v_read = apply_so4_odd_f64(cb_x1, p.c_scat, p.s_scat);
        } else if p.cb_tap_mask != 0 && p.has_any_ap {
            tr.cb_x1 = x1;
            tr.cb_v_read = apply_so4_odd_f64(x1, p.c_scat, p.s_scat);
        } else {
            tr.cb_x1 = x1;
            tr.cb_v_read = tr.v_read;
        }
        tr
    }

    /// Evaluates Step 10 `Pass A` pure-wet post-convolver output (`m_tap`, quadrature AM, Givens,
    /// `5 Hz` wet DC blocker) and updates wet DC state (`last_wet_sums` saved for trace).
    pub(crate) fn step_wet_output(&mut self, top: &OpTTopRead) -> (f64, f64) {
        let (wl_raw, wr_raw, yl, yr, wl_sum, wr_sum) = self.eval_wet_raw_and_dc(top);
        self.wet_raw_prev = [wl_raw, wr_raw];
        self.wet_out_prev = [yl, yr];
        self.last_wet_sums = [wl_sum, wr_sum];
        (yl, yr)
    }

    /// Evaluates Step 10 `Pass B` End-of-Frame loop feedback writeback (`M_fb(alpha, beta)`,
    /// `eta_even` shimmer, `x_q` injection + `s_sum`, damping, loop DC, `freeze_ortho_mix`).
    pub(crate) fn step_end_of_frame_feedback(
        &mut self,
        top: &OpTTopRead,
        x_l: f64,
        x_r: f64,
        s_sum_l: f64,
        s_sum_r: f64,
    ) {
        let p = &self.p;
        self.ap_buf.push(top.ap_v);

        let v_ceil = f64::from(TANK_MAX_V_CEIL_F32);
        let gain_scale = p.g_loop_eff * p.sigma_sat;
        let mut v_loop = [0.0_f64; 4];
        let mut d_loop_dv = [0.0_f64; 4];
        let mut d_loop_dg_eff = [0.0_f64; 4];
        let mut d_loop_dsigma = [0.0_f64; 4];
        for k in 0..4 {
            let (vl, dv, dgs) = cubic_soft_sat_and_deriv(top.v_read[k], gain_scale, p.inv_sigma_23);
            let scaled = top.v_read[k] * p.inv_sigma_23;
            let v_norm = scaled.clamp(-1.0, 1.0);
            let cubic = v_norm * (1.5 - 0.5 * v_norm * v_norm);
            let raw_sat = gain_scale * cubic;
            v_loop[k] = vl;
            d_loop_dv[k] = dv;
            d_loop_dg_eff[k] = dgs * p.sigma_sat;
            d_loop_dsigma[k] = if raw_sat.abs() < v_ceil {
                p.g_loop_eff * v_norm * v_norm * v_norm
            } else {
                0.0
            };
        }

        let r_giv = [
            p.cos_psi * v_loop[0] - p.sin_psi * v_loop[1],
            p.sin_psi * v_loop[0] + p.cos_psi * v_loop[1],
            p.cos_psi * v_loop[2] - p.sin_psi * v_loop[3],
            p.sin_psi * v_loop[2] + p.cos_psi * v_loop[3],
        ];
        let half_sum = 0.5 * (r_giv[0] + r_giv[1] + r_giv[2] + r_giv[3]);
        let m_fb_out: [f64; 4] = if p.m_fb_alpha >= 1.0 {
            core::array::from_fn(|k| r_giv[k] - half_sum)
        } else {
            let rot = [
                p.m_fb_cos_beta * r_giv[0] - p.m_fb_sin_beta * r_giv[1],
                p.m_fb_sin_beta * r_giv[0] + p.m_fb_cos_beta * r_giv[1],
                p.m_fb_cos_beta * r_giv[2] - p.m_fb_sin_beta * r_giv[3],
                p.m_fb_sin_beta * r_giv[2] + p.m_fb_cos_beta * r_giv[3],
            ];
            let om_a = 1.0 - p.m_fb_alpha;
            core::array::from_fn(|k| p.m_fb_alpha * (r_giv[k] - half_sum) + om_a * rot[k])
        };

        let mut eta_lpf_next = [0.0_f64; 4];
        let mut fb_core = m_fb_out;
        let one_m_eta = 1.0 - p.eta_lpf_pole;
        for k in 0..4 {
            let abs_v = v_loop[k].abs();
            let lpf_n = one_m_eta * abs_v + p.eta_lpf_pole * self.eta_lpf_state[k];
            self.eta_lpf_state[k] = lpf_n;
            eta_lpf_next[k] = lpf_n;
            fb_core[k] += p.eta_even * (abs_v - lpf_n);
        }

        let xq = [x_l, x_r, x_l, x_r];
        let sq = [s_sum_l, s_sum_r, s_sum_l, s_sum_r];
        let one_m_dp = 1.0 - p.damp_eff;
        let mut v_fb = [0.0_f64; 4];
        let mut v_damp = [0.0_f64; 4];
        let mut y_dc = [0.0_f64; 4];
        let half_r_win = 0.5 * (top.r_win[0] + top.r_win[1] + top.r_win[2] + top.r_win[3]);
        let mut wr_t = [0.0_f64; 4];
        for k in 0..4 {
            let fb = fb_core[k] + p.input_gains[k] * xq[k] + sq[k];
            let dp_prev = self.damp_state[k];
            let vd = one_m_dp * fb + p.damp_eff * dp_prev;
            let ydc = p.alpha_loop_dc * (vd - self.dc_x_prev[k]) + p.r_dc_eff * self.dc_y_prev[k];
            self.damp_state[k] = vd;
            self.dc_x_prev[k] = vd;
            self.dc_y_prev[k] = ydc;
            v_fb[k] = fb;
            v_damp[k] = vd;
            y_dc[k] = ydc;
            let r_hold = top.r_win[k] - p.freeze_ortho_mix * half_r_win;
            wr_t[k] = p.taper * ydc + p.mu_freeze * r_hold;
        }
        self.w_ring.push(wr_t);

        if !self.frames.capacity().eq(&0) {
            self.frames.push(OpTEndFrameTrace {
                top: *top,
                v_loop,
                d_loop_dv,
                d_loop_dg_eff,
                d_loop_dsigma,
                eta_lpf_next,
                v_fb,
                v_damp,
                y_dc,
                wl_sum: self.last_wet_sums[0],
                wr_sum: self.last_wet_sums[1],
            });
        }
        self.t_idx += 1;
    }

    pub(crate) fn step_end_of_frame_write(
        &mut self,
        top: &OpTTopRead,
        x_l: f64,
        x_r: f64,
    ) -> (f64, f64) {
        let (yl, yr) = self.step_wet_output(top);
        self.step_end_of_frame_feedback(top, x_l, x_r, 0.0, 0.0);
        (yl, yr)
    }

    #[inline]
    fn eval_wet_raw_and_dc(&self, top: &OpTTopRead) -> (f64, f64, f64, f64, f64, f64) {
        let p = &self.p;
        let (mut wl_sum, mut wr_sum) = (0.0_f64, 0.0_f64);
        for k in 0..4 {
            let am_l = 1.0 + p.am_depth * top.c_lfo[k];
            let am_r = 1.0 + p.am_depth * top.s_lfo[k];
            wl_sum += (p.m_tap[k] * p.wet_tap_l[k] * am_l) * top.v_read[k];
            wr_sum += (p.m_tap[k] * p.wet_tap_r[k] * am_r) * top.v_read[k];
        }
        let wl_raw = p.cos_psi * wl_sum - p.sin_psi * wr_sum;
        let wr_raw = p.sin_psi * wl_sum + p.cos_psi * wr_sum;
        let yl =
            p.alpha_wet_dc * (wl_raw - self.wet_raw_prev[0]) + p.wet_dc_pole * self.wet_out_prev[0];
        let yr =
            p.alpha_wet_dc * (wr_raw - self.wet_raw_prev[1]) + p.wet_dc_pole * self.wet_out_prev[1];
        (wl_raw, wr_raw, yl, yr, wl_sum, wr_sum)
    }
}
