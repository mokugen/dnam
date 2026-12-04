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

/// Stateful per-quad streaming evaluator used both in standalone batch calls and inside
/// frame-coupled [`super::super::causal_loop`] execution.
pub(crate) struct OpTQuadStepState {
    pub p: OpTResolvedParams,
    pub w_ring: Vec<[f64; 4]>,
    pub ap_buf: Vec<[f64; 4]>,
    pub damp_state: [f64; 4],
    pub dc_x_prev: [f64; 4],
    pub dc_y_prev: [f64; 4],
    pub eta_lpf_state: [f64; 4],
    pub wet_raw_prev: [f64; 2],
    pub wet_out_prev: [f64; 2],
    pub last_wet_sums: [f64; 2],
    pub frames: Vec<OpTEndFrameTrace>,
    pub t_idx: usize,
}

impl OpTQuadStepState {
    pub(crate) fn new(p: OpTResolvedParams, n_frames: usize, record_trace: bool) -> Self {
        Self {
            p,
            w_ring: Vec::with_capacity(n_frames),
            ap_buf: Vec::with_capacity(n_frames),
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
            t_idx: 0,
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
        let s_m1 = if t + 1 >= dk && t + 1 - dk < self.w_ring.len() {
            self.w_ring[t + 1 - dk][k]
        } else {
            0.0
        };
        let s_0 = if t >= dk { self.w_ring[t - dk][k] } else { 0.0 };
        let s_1 = if t > dk {
            self.w_ring[t - dk - 1][k]
        } else {
            0.0
        };
        let s_2 = if t >= dk + 2 {
            self.w_ring[t - dk - 2][k]
        } else {
            0.0
        };
        let (rr, d_mu, _) = blend_catmull_rom_with_derivs(s_m1, s_0, s_1, s_2, mu_frac, half_alpha);
        let y_curv = omt * (2.0 * s_0 - s_m1 - s_1) + mu_frac * (2.0 * s_1 - s_0 - s_2);
        (dk, mu_frac, rr, d_mu, mu_frac * omt * y_curv)
    }

    pub(crate) fn step_top_of_frame_read(&self) -> OpTTopRead {
        let t = self.t_idx;
        let tf = t as f64;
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
                let del = if t >= d_ap {
                    self.ap_buf[t - d_ap][k]
                } else {
                    0.0
                };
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

    /// Evaluates causal wet stereo output `(yl, yr)` for `top` without mutating quad state.
    #[inline]
    pub(crate) fn preview_wet_output(&self, top: &OpTTopRead) -> (f64, f64) {
        let (_, _, yl, yr, _, _) = self.eval_wet_raw_and_dc(top);
        (yl, yr)
    }
}

#[cfg(test)]
mod tests {
    use crate::control::cp1::Cp1WireBundle;
    use crate::control::gra::model::{GraParams, GraTierProfile};
    use crate::control::gra::wire::pack_gra_into_wire;
    use crate::runner::TrainRunner;
    use crate::solver::model::{SonaModelF64, snap_model_fp16};
    use crate::solver::pass2_opt::eval::eval_model_pass2_audio;
    use crate::solver::pass5_emit::{Pass5EmitConfig, encode_model_to_dnam_bin};
    use dnam_kernels::f32_to_fp16;
    use dnam_vm::bin::{Arena0ControlBusWire, Arena3ControlBusWire, DnamBinView};
    use dnam_vm::math::DefaultMathBackend;
    use dnam_vm::{SonaVm, Tier};
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::{F32, U16};

    #[test]
    fn test_op_t_quad_matches_sona_vm_for_local_ratios_bipolar_g_loop_and_bound_cb_lfo() {
        let n = 128_usize;
        let sr = 48_000.0_f64;
        let in_l: Vec<f64> = (0..n).map(|t| 0.40 * ((t as f64) * 0.11).sin()).collect();
        let in_r: Vec<f64> = (0..n).map(|t| -0.35 * ((t as f64) * 0.17).cos()).collect();
        let in_l32: Vec<f32> = in_l.iter().map(|&v| v as f32).collect();
        let in_r32: Vec<f32> = in_r.iter().map(|&v| v as f32).collect();
        let runner = TrainRunner::cpu();

        // 0. Sanity: static delay-only Op-T parity vs SonaVm.
        {
            let mut m0 = SonaModelF64::new(sr);
            m0.oversample_upper_tiers_2x = true;
            m0.direct_s2_u_gain = [1.0, 1.0];
            m0.tank_dry_mix = 0.0;
            let t0 = &mut m0.transport_quads[0];
            t0.delay_samples = [19.5, 29.25, 37.75, 43.125];
            t0.g_loop = -0.78;
            t0.input_gains = [0.6, -0.4, 0.35, -0.25];
            t0.wet_tap_l = [0.7, 0.2, -0.4, 0.15];
            t0.wet_tap_r = [-0.15, 0.65, 0.25, -0.35];
            t0.ext_f32 = true;
            snap_model_fp16(&mut m0);
            let b0 = encode_model_to_dnam_bin(&m0, Pass5EmitConfig::default()).unwrap();
            let v0 = DnamBinView::parse(&b0).unwrap();
            let mut vm0 =
                SonaVm::<DefaultMathBackend>::from_view_owned(&v0, Tier::Lite, sr as f32, false)
                    .unwrap();
            let lat0 = vm0.get_latency_samples();
            let mut i0l = in_l32.clone();
            i0l.resize(n + lat0, 0.0);
            let mut i0r = in_r32.clone();
            i0r.resize(n + lat0, 0.0);
            let mut o0l = vec![0.0_f32; n + lat0];
            let mut o0r = vec![0.0_f32; n + lat0];
            vm0.process_block(&i0l, &i0r, &mut o0l, &mut o0r).unwrap();
            let p0 = eval_model_pass2_audio(&runner, &m0, &in_l, &in_r, 4).unwrap();
            let mut max_diff = 0.0_f64;
            let mut max_t = 0_usize;
            for t in 16..n {
                let d = (f64::from(o0l[lat0 + t]) - p0.pred_l()[t]).abs();
                if d > max_diff {
                    max_diff = d;
                    max_t = t;
                }
            }
            assert!(
                max_diff < 2.0e-5,
                "static L max_diff={max_diff} at t={max_t}: vm_slice={:?} p2_slice={:?}",
                &o0l[lat0 + max_t.saturating_sub(2)..(lat0 + max_t + 3).min(o0l.len())],
                &p0.pred_l()[max_t.saturating_sub(2)..(max_t + 3).min(n)],
            );
        }

        // 1. Local multi-rate LFO ratios + bipolar g_loop < 0 + negative wide ramp rate (-48 Hz).
        let mut model_local = SonaModelF64::new(sr);
        model_local.oversample_upper_tiers_2x = true;
        model_local.direct_s2_u_gain = [1.0, 1.0];
        model_local.tank_dry_mix = 0.0;
        let tq = &mut model_local.transport_quads[0];
        tq.delay_samples = [19.5, 29.25, 37.75, 43.125];
        tq.ramp_spans_samples = [6.0, 4.0, 8.0, 5.0];
        tq.g_loop = -0.78;
        tq.damp_pole = 0.25;
        tq.lfo_rate_hz = 4.5;
        tq.lfo_rate_ratio = [1.0, 0.5, 0.25, 0.75];
        tq.ramp_rate_hz = -48.0;
        tq.lfo_depths = [2.5, 1.75, 3.0, 1.25];
        tq.input_gains = [0.6, -0.4, 0.35, -0.25];
        tq.wet_tap_l = [0.7, 0.2, -0.4, 0.15];
        tq.wet_tap_r = [-0.15, 0.65, 0.25, -0.35];
        tq.allpass_delays = [3, 5, 7, 11];
        tq.allpass_g = [0.25, -0.20, 0.30, -0.15];
        tq.lfo_phase_off_q16 = [0, 16_384, 32_768, 49_152];
        tq.ramp_phase_off_q16 = [0, 32_768, 16_384, 49_152];
        tq.window_depth = 0.5;
        tq.scat_psi = 0.35;
        tq.ext_f32 = true;
        snap_model_fp16(&mut model_local);

        let bin_local = encode_model_to_dnam_bin(&model_local, Pass5EmitConfig::default()).unwrap();
        let view_local = DnamBinView::parse(&bin_local).unwrap();
        let mut vm_local = SonaVm::<DefaultMathBackend>::from_view_owned(
            &view_local,
            Tier::Lite,
            sr as f32,
            false,
        )
        .unwrap();
        let lat_local = vm_local.get_latency_samples();
        let mut in_pad_l = in_l32.clone();
        in_pad_l.resize(n + lat_local, 0.0);
        let mut in_pad_r = in_r32.clone();
        in_pad_r.resize(n + lat_local, 0.0);
        let mut vm_l = vec![0.0_f32; n + lat_local];
        let mut vm_r = vec![0.0_f32; n + lat_local];
        vm_local
            .process_block(&in_pad_l, &in_pad_r, &mut vm_l, &mut vm_r)
            .unwrap();
        let p2_local = eval_model_pass2_audio(&runner, &model_local, &in_l, &in_r, 4).unwrap();
        for t in 16..n {
            assert!(
                (f64::from(vm_l[lat_local + t]) - p2_local.pred_l()[t]).abs() < 2.0e-5,
                "local L mismatch at {t}: vm={} p2={} vm_slice={:?} p2_slice={:?}",
                vm_l[lat_local + t],
                p2_local.pred_l()[t],
                &vm_l[lat_local + 16..lat_local + 32],
                &p2_local.pred_l()[16..32],
            );
            assert!(
                (f64::from(vm_r[lat_local + t]) - p2_local.pred_r()[t]).abs() < 2.0e-5,
                "local R mismatch at {t}: vm={} p2={}",
                vm_r[lat_local + t],
                p2_local.pred_r()[t]
            );
        }

        // 2. Bound ControlBus Quad-LFO (`lfo_lane_src_packed = 0x4321`) + Chebyshev-2 skew parity.
        let mut gra = GraParams::zeros(GraTierProfile::Lite, 4);
        gra.dyn_gate.quad_lfo_active = true;
        gra.dyn_gate.lfo_active_mask = 0x0F;
        let hz_to_dphi = |hz: f64| -> f64 { hz * core::f64::consts::TAU * 16.0 / 48_000.0 };
        gra.dyn_gate.lfo_dphi_train_ext = [hz_to_dphi(4.2), hz_to_dphi(6.8)];
        gra.dyn_gate.lfo_skew_ext = [0.40, -0.35];

        let mut a0_cb = Arena0ControlBusWire::new_zeroed();
        a0_cb.lfo_dphi_train = [
            F32::new(hz_to_dphi(1.8) as f32),
            F32::new(hz_to_dphi(3.1) as f32),
        ];
        a0_cb.lfo_skew_fp16 = [U16::new(f32_to_fp16(0.35)), U16::new(f32_to_fp16(-0.45))];
        a0_cb.tank_dry_mix_fp16 = U16::new(0);
        let mut a3_cb = Arena3ControlBusWire::new_zeroed();
        let mut overflow = Vec::new();
        pack_gra_into_wire(Some(&gra), None, &mut a0_cb, &mut a3_cb, &mut overflow).unwrap();

        let mut model_bound = SonaModelF64::new(sr);
        model_bound.oversample_upper_tiers_2x = true;
        model_bound.direct_s2_u_gain = [1.0, 1.0];
        model_bound.tank_dry_mix = 0.0;
        model_bound.control_bus = Some(Cp1WireBundle {
            arena0_cb: a0_cb,
            arena3_cb: a3_cb,
            tsyn: Vec::new(),
            cp1_overflow: overflow,
            contributor_count: 0,
            distinct_controls: 0,
        });
        let tb = &mut model_bound.transport_quads[0];
        tb.delay_samples = [21.5, 31.25, 41.75, 53.5];
        tb.g_loop = -0.65;
        tb.lfo_depths = [2.4, 2.0, 2.8, 1.6];
        tb.lfo_rate_ratio = [1.0; 4];
        tb.lfo_lane_src_packed = 0x4321;
        tb.input_gains = [0.55, -0.42, 0.38, -0.27];
        tb.wet_tap_l = [0.65, 0.22, -0.45, 0.18];
        tb.wet_tap_r = [0.14, -0.58, 0.26, 0.41];
        tb.lfo_phase_off_q16 = [0, 16_384, 32_768, 49_152];
        tb.ext_f32 = true;
        snap_model_fp16(&mut model_bound);

        let bin_bound = encode_model_to_dnam_bin(&model_bound, Pass5EmitConfig::default()).unwrap();
        let view_bound = DnamBinView::parse(&bin_bound).unwrap();
        let mut vm_bound = SonaVm::<DefaultMathBackend>::from_view_owned(
            &view_bound,
            Tier::Lite,
            sr as f32,
            false,
        )
        .unwrap();
        let lat_bound = vm_bound.get_latency_samples();
        let mut in_pad_bl = in_l32;
        in_pad_bl.resize(n + lat_bound, 0.0);
        let mut in_pad_br = in_r32;
        in_pad_br.resize(n + lat_bound, 0.0);
        let mut vm_bl = vec![0.0_f32; n + lat_bound];
        let mut vm_br = vec![0.0_f32; n + lat_bound];
        vm_bound
            .process_block(&in_pad_bl, &in_pad_br, &mut vm_bl, &mut vm_br)
            .unwrap();
        let p2_bound = eval_model_pass2_audio(&runner, &model_bound, &in_l, &in_r, 4).unwrap();
        for t in 16..n {
            assert!(
                (f64::from(vm_bl[lat_bound + t]) - p2_bound.pred_l()[t]).abs() < 5.0e-5,
                "bound L mismatch at {t}: vm={} p2={}",
                vm_bl[lat_bound + t],
                p2_bound.pred_l()[t]
            );
            assert!(
                (f64::from(vm_br[lat_bound + t]) - p2_bound.pred_r()[t]).abs() < 5.0e-5,
                "bound R mismatch at {t}: vm={} p2={}",
                vm_br[lat_bound + t],
                p2_bound.pred_r()[t]
            );
        }
    }

    #[test]
    fn test_op_t_v4_remaining_fields_and_bank_coupling_match_sona_vm_across_sample_rates() {
        let n = 512_usize;
        let in_l: Vec<f64> = (0..n).map(|t| 0.35 * ((t as f64) * 0.11).sin()).collect();
        let in_r: Vec<f64> = (0..n).map(|t| -0.30 * ((t as f64) * 0.17).cos()).collect();
        let in_l32: Vec<f32> = in_l.iter().map(|&v| v as f32).collect();
        let in_r32: Vec<f32> = in_r.iter().map(|&v| v as f32).collect();
        let runner = TrainRunner::cpu();

        for &sr in &[44_100.0_f64, 48_000.0_f64, 96_000.0_f64, 192_000.0_f64] {
            let mut model = SonaModelF64::new(sr);
            model.sample_rate_hz = sr;
            model.oversample_upper_tiers_2x = true;
            model.direct_s2_u_gain = [1.0, 1.0];
            model.tank_dry_mix = 0.25;

            let mut a0_cb = Arena0ControlBusWire::new_zeroed();
            let hz_to_dphi = |hz: f64| -> f64 { hz * core::f64::consts::TAU * 16.0 / 48_000.0 };
            a0_cb.lfo_dphi_train = [
                F32::new(hz_to_dphi(2.4) as f32),
                F32::new(hz_to_dphi(4.8) as f32),
            ];
            a0_cb.lfo_skew_fp16 = [U16::new(f32_to_fp16(0.35)), U16::new(f32_to_fp16(-0.40))];
            a0_cb.tank_dry_mix_fp16 = U16::new(f32_to_fp16(0.25));
            model.control_bus = Some(Cp1WireBundle {
                arena0_cb: a0_cb,
                arena3_cb: Arena3ControlBusWire::new_zeroed(),
                tsyn: Vec::new(),
                cp1_overflow: Vec::new(),
                contributor_count: 0,
                distinct_controls: 0,
            });

            let delays = [
                [46.0, 52.0, 59.0, 67.0],
                [53.0, 61.0, 71.0, 79.0],
                [64.0, 73.0, 83.0, 89.0],
                [77.0, 85.0, 97.0, 107.0],
            ];
            for q in 0..4 {
                let tq = &mut model.transport_quads[q];
                tq.delay_samples = delays[q];
                tq.g_loop = if q % 2 == 0 { 0.65 } else { -0.58 };
                tq.r_dc = 0.985;
                tq.damp_pole = 0.28;
                tq.lfo_rate_hz = 3.2;
                tq.lfo_depths = if q == 0 {
                    [0.0; 4]
                } else {
                    [0.8, 0.6, 0.9, 0.5]
                };
                tq.lfo_lane_src_packed = 0x1212;
                tq.input_gains = [0.45, -0.35, 0.30, -0.25];
                tq.wet_tap_l = [0.55, 0.18, -0.32, 0.12];
                tq.wet_tap_r = [0.15, -0.50, 0.22, 0.36];
                tq.fb_psi = 0.28;
                tq.scat_psi = 0.31;
                tq.freeze_mix = 0.30;
                tq.m_tap = [0.85, 0.60, 0.92, 0.45];
                tq.m_series = [0.45, -0.30, 0.25, 0.20, -0.35, 0.40];
                tq.m_fb_alpha = 0.55;
                tq.m_fb_beta = -1.75;
                tq.am_depth = -0.65;
                tq.eta_even = -0.35;
                tq.alpha_sum_fb = if q % 2 == 0 { -0.25 } else { 0.22 };
                tq.freeze_ortho_mix = 0.75;
                tq.ext_f32 = true;
            }
            snap_model_fp16(&mut model);

            let bin = encode_model_to_dnam_bin(&model, Pass5EmitConfig::default()).unwrap();
            let view = DnamBinView::parse(&bin).unwrap();
            let mut vm =
                SonaVm::<DefaultMathBackend>::from_view_owned(&view, Tier::Ultra, sr as f32, false)
                    .unwrap();
            let lat = vm.get_latency_samples();
            let mut in_pl = in_l32.clone();
            in_pl.resize(n + lat, 0.0);
            let mut in_pr = in_r32.clone();
            in_pr.resize(n + lat, 0.0);
            let mut vm_l = vec![0.0_f32; n + lat];
            let mut vm_r = vec![0.0_f32; n + lat];
            vm.process_block(&in_pl, &in_pr, &mut vm_l, &mut vm_r)
                .unwrap();

            let p2 = eval_model_pass2_audio(&runner, &model, &in_l, &in_r, 10).unwrap();
            let mut max_err = 0.0_f64;
            for t in 16..n {
                max_err = max_err
                    .max((f64::from(vm_l[lat + t]) - p2.pred_l()[t]).abs())
                    .max((f64::from(vm_r[lat + t]) - p2.pred_r()[t]).abs());
            }
            assert!(
                max_err < 1.0e-4,
                "Op-T v4 parity mismatch at sr={sr}: max_err={max_err}"
            );
        }
    }
}
