//! Exact reverse-time BPTT for all 38 continuous `TransportQuad` parameters (delays, LFO
//! modulation, grain ramps, Hermite-Hann diagonal window, `SO(4)` scattering, Schroeder allpass,
//! pitch-down `g_loop_eff`, cubic `sigma_sat`, Givens `fb_psi`, HF damping, loop DC pole `r_dc`,
//! continuous `freeze_mix`, injection/wet taps) and frame-stepped crossbar feedback
//! (`ref[train.pipeline.backbone-trajectory-opt]`).

use core::f64::consts::TAU;

use super::forward::OpTQuadStepState;
use super::{
    OpTQuadAdjointGrads, apply_so4_even_transpose_f64, apply_so4_odd_transpose_f64,
    so4_theta_grad_f64,
};

/// Reverse-time per-quad BPTT accumulators supporting both batch and frame-interleaved
/// [`super::super::causal_loop`] stepping.
pub(crate) struct OpTQuadReverseState {
    pub adj_w: Vec<[f64; 4]>,
    pub adj_ap_w: Vec<[f64; 4]>,
    pub adj_ydc_next: [f64; 4],
    pub adj_vd_next_dc: [f64; 4],
    pub adj_vd_next_dp: [f64; 4],
    pub adj_out_wet_next: [f64; 2],
    pub adj_raw_wet_next: [f64; 2],
    pub d_theta_scat: f64,
    pub d_g_loop_eff: f64,
    pub d_half_alpha: f64,
    pub d_r_dc_eff: f64,
    pub d_damp_eff: f64,
    pub grads: OpTQuadAdjointGrads,
}

impl OpTQuadReverseState {
    pub(crate) fn new(n_frames: usize) -> Self {
        Self {
            adj_w: vec![[0.0_f64; 4]; n_frames],
            adj_ap_w: vec![[0.0_f64; 4]; n_frames],
            adj_ydc_next: [0.0; 4],
            adj_vd_next_dc: [0.0; 4],
            adj_vd_next_dp: [0.0; 4],
            adj_out_wet_next: [0.0; 2],
            adj_raw_wet_next: [0.0; 2],
            d_theta_scat: 0.0,
            d_g_loop_eff: 0.0,
            d_half_alpha: 0.0,
            d_r_dc_eff: 0.0,
            d_damp_eff: 0.0,
            grads: OpTQuadAdjointGrads::default(),
        }
    }

    /// Backprops frame `t` End-of-Frame wet output + loop writeback, returning
    /// `(d_v_read_end, d_r_win_freeze, d_x_l, d_x_r)`.
    pub(crate) fn reverse_end_of_frame_write(
        &mut self,
        fwd: &OpTQuadStepState,
        t: usize,
        x_l: f64,
        x_r: f64,
        d_out_l: f64,
        d_out_r: f64,
    ) -> ([f64; 4], [f64; 4], f64, f64) {
        let p = &fwd.p;
        let tr = &fwd.frames[t];
        let top = &tr.top;

        let d_yl = d_out_l + p.wet_dc_pole * self.adj_out_wet_next[0];
        let d_yr = d_out_r + p.wet_dc_pole * self.adj_out_wet_next[1];
        self.adj_out_wet_next = [d_yl, d_yr];

        let d_wl_raw = p.alpha_wet_dc * d_yl + self.adj_raw_wet_next[0];
        let d_wr_raw = p.alpha_wet_dc * d_yr + self.adj_raw_wet_next[1];
        self.adj_raw_wet_next = [-p.alpha_wet_dc * d_yl, -p.alpha_wet_dc * d_yr];

        let d_wl_sum = p.cos_psi * d_wl_raw + p.sin_psi * d_wr_raw;
        let d_wr_sum = -p.sin_psi * d_wl_raw + p.cos_psi * d_wr_raw;
        if p.fb_psi_open {
            self.grads.d_fb_psi += d_wl_raw * (-p.sin_psi * tr.wl_sum - p.cos_psi * tr.wr_sum)
                + d_wr_raw * (p.cos_psi * tr.wl_sum - p.sin_psi * tr.wr_sum);
        }

        let mut d_vr_end = [0.0_f64; 4];
        let mut d_rwin_freeze = [0.0_f64; 4];
        let mut adj_vfb = [0.0_f64; 4];
        let xq = [x_l, x_r, x_l, x_r];
        let one_m_dp = 1.0 - p.damp_eff;

        for k in 0..4 {
            if p.wet_tap_l_open[k] {
                self.grads.d_wet_tap_l[k] += d_wl_sum * top.v_read[k];
            }
            if p.wet_tap_r_open[k] {
                self.grads.d_wet_tap_r[k] += d_wr_sum * top.v_read[k];
            }
            d_vr_end[k] += d_wl_sum * p.wet_tap_l[k] + d_wr_sum * p.wet_tap_r[k];

            let aw = self.adj_w[t][k];
            if p.mu_freeze_open {
                self.grads.d_freeze_mix += aw * (top.r_win[k] - tr.y_dc[k]);
            }
            d_rwin_freeze[k] = p.mu_freeze * aw;

            let adj_ydc = p.taper * aw + p.r_dc_eff * self.adj_ydc_next[k];
            self.adj_ydc_next[k] = adj_ydc;
            let vd_prev = if t > 0 {
                fwd.frames[t - 1].v_damp[k]
            } else {
                0.0
            };
            let ydc_prev = if t > 0 {
                fwd.frames[t - 1].y_dc[k]
            } else {
                0.0
            };
            self.d_r_dc_eff += adj_ydc * (0.5 * (tr.v_damp[k] - vd_prev) + ydc_prev);

            let adj_vd = p.alpha_loop_dc * adj_ydc
                + self.adj_vd_next_dc[k]
                + p.damp_eff * self.adj_vd_next_dp[k];
            self.adj_vd_next_dc[k] = -p.alpha_loop_dc * adj_ydc;
            self.adj_vd_next_dp[k] = adj_vd;

            self.d_damp_eff += adj_vd * (vd_prev - tr.v_fb[k]);
            adj_vfb[k] = one_m_dp * adj_vd;
            if p.input_gain_open[k] {
                self.grads.d_input_gains[k] += adj_vfb[k] * xq[k];
            }
        }
        let d_x_l = adj_vfb[0] * p.input_gains[0] + adj_vfb[2] * p.input_gains[2];
        let d_x_r = adj_vfb[1] * p.input_gains[1] + adj_vfb[3] * p.input_gains[3];

        let half_adj = 0.5 * (adj_vfb[0] + adj_vfb[1] + adj_vfb[2] + adj_vfb[3]);
        let a_rg = [
            adj_vfb[0] - half_adj,
            adj_vfb[1] - half_adj,
            adj_vfb[2] - half_adj,
            adj_vfb[3] - half_adj,
        ];
        if p.fb_psi_open {
            self.grads.d_fb_psi += a_rg[0] * (-p.sin_psi * tr.v_loop[0] - p.cos_psi * tr.v_loop[1])
                + a_rg[1] * (p.cos_psi * tr.v_loop[0] - p.sin_psi * tr.v_loop[1])
                + a_rg[2] * (-p.sin_psi * tr.v_loop[2] - p.cos_psi * tr.v_loop[3])
                + a_rg[3] * (p.cos_psi * tr.v_loop[2] - p.sin_psi * tr.v_loop[3]);
        }
        let a_vloop = [
            p.cos_psi * a_rg[0] + p.sin_psi * a_rg[1],
            -p.sin_psi * a_rg[0] + p.cos_psi * a_rg[1],
            p.cos_psi * a_rg[2] + p.sin_psi * a_rg[3],
            -p.sin_psi * a_rg[2] + p.cos_psi * a_rg[3],
        ];

        for k in 0..4 {
            self.d_g_loop_eff += a_vloop[k] * tr.d_loop_dg_eff[k];
            if p.sigma_open {
                self.grads.d_sigma_knee += a_vloop[k] * tr.d_loop_dsigma[k];
            }
            d_vr_end[k] += a_vloop[k] * tr.d_loop_dv[k];
        }
        (d_vr_end, d_rwin_freeze, d_x_l, d_x_r)
    }

    /// Backprops Top-of-Frame reads `d_v_reads = [d_v_read_end, d_cb_v_read]` through `R_odd`,
    /// Schroeder allpass / stateless `SO(4)`, `R_even`, Hermite-Hann diagonal window, and
    /// time-varying Catmull-Rom (with `d_os_tap` dual read support).
    pub(crate) fn reverse_top_of_frame_read(
        &mut self,
        fwd: &OpTQuadStepState,
        t: usize,
        d_v_reads: [[f64; 4]; 2],
        d_r_win_freeze: [f64; 4],
    ) {
        let p = &fwd.p;
        let top = &fwd.frames[t].top;
        let [d_vr_end, d_vr_cb] = d_v_reads;
        let (d_vr_primary, stateless_cb) = if !p.need_dual && p.cb_tap_mask != 0 && p.has_any_ap {
            (d_vr_end, true)
        } else if !p.need_dual {
            (core::array::from_fn(|k| d_vr_end[k] + d_vr_cb[k]), false)
        } else {
            (d_vr_end, false)
        };

        let g_y1_t = apply_so4_odd_transpose_f64(d_vr_primary, p.c_scat, p.s_scat);
        let mut g_x1_t = [0.0_f64; 4];
        for k in 0..4 {
            let d_ap = p.ap_delays[k];
            if d_ap > 0 {
                let g_ap = p.ap_g_eff[k];
                let d_ap_v = g_ap * g_y1_t[k] + self.adj_ap_w[t][k];
                g_x1_t[k] = d_ap_v;
                if t >= d_ap {
                    self.adj_ap_w[t - d_ap][k] += g_y1_t[k] - g_ap * d_ap_v;
                }
                let d_ap_g_eff = g_y1_t[k] * top.ap_v[k] - d_ap_v * top.ap_delayed[k];
                if p.ap_g_open[k] {
                    self.grads.d_allpass_g[k] += d_ap_g_eff * p.taper;
                }
                if p.mu_freeze_open {
                    let ag_base = p.ap_g_eff[k] / p.taper.max(1.0e-12);
                    self.grads.d_freeze_mix += -d_ap_g_eff * ag_base;
                }
            } else {
                g_x1_t[k] = g_y1_t[k];
            }
        }
        self.d_theta_scat += so4_theta_grad_f64(d_vr_primary, top.v_read, g_x1_t, top.x1);
        let mut g_r_win_scat = apply_so4_even_transpose_f64(g_x1_t, p.c_scat, p.s_scat);

        if stateless_cb {
            let g_cb_x1 = apply_so4_odd_transpose_f64(d_vr_cb, p.c_scat, p.s_scat);
            self.d_theta_scat += so4_theta_grad_f64(d_vr_cb, top.cb_v_read, g_cb_x1, top.cb_x1);
            let g_cb_rwin = apply_so4_even_transpose_f64(g_cb_x1, p.c_scat, p.s_scat);
            for k in 0..4 {
                g_r_win_scat[k] += g_cb_rwin[k];
            }
        }

        for k in 0..4 {
            let d_rwin = d_r_win_freeze[k] + g_r_win_scat[k];
            self.pullback_r_win_lane(fwd, t, k, d_rwin, false);
        }

        if p.need_dual {
            let g_cb_x1 = apply_so4_odd_transpose_f64(d_vr_cb, p.c_scat, p.s_scat);
            self.d_theta_scat += so4_theta_grad_f64(d_vr_cb, top.cb_v_read, g_cb_x1, top.cb_x1);
            let g_cb_rwin = apply_so4_even_transpose_f64(g_cb_x1, p.c_scat, p.s_scat);
            for k in 0..4 {
                self.pullback_r_win_lane(fwd, t, k, g_cb_rwin[k], true);
            }
        }
    }

    fn pullback_r_win_lane(
        &mut self,
        fwd: &OpTQuadStepState,
        t: usize,
        k: usize,
        d_rwin: f64,
        is_cb_dual: bool,
    ) {
        if d_rwin == 0.0 {
            return;
        }
        let p = &fwd.p;
        let top = &fwd.frames[t].top;
        let (r_raw, d_half_v, d_tau_vread, tau_open, dk, mu) = if is_cb_dual {
            (
                top.cb_r_raw[k],
                top.cb_d_half_v[k],
                top.cb_d_tau_vread[k],
                top.cb_tau_open[k],
                top.cb_d_int[k],
                top.cb_mu_frac[k],
            )
        } else {
            (
                top.r_raw[k],
                top.d_half_v[k],
                top.d_tau_vread[k],
                top.tau_open[k],
                top.d_int[k],
                top.mu_frac[k],
            )
        };
        let tf = t as f64;
        let ramp_active = p.ramp_rate_hz.abs() > 1.0e-6;

        let d_win_w = d_rwin * r_raw;
        let d_h_win = d_win_w * top.mu_win[k];
        if p.ramp_rate_open {
            self.grads.d_ramp_rate_hz +=
                d_h_win * top.dh_du_tri[k] * top.du_dphi_tri[k] * (tf / p.sr);
        }
        let d_mu_win = d_win_w * (top.h_win[k] - 1.0);
        let cg = top.click_guard_raw[k].clamp(0.0, 1.0);
        let wd_dominates = p.window_depth >= cg;
        let cg_dominates = cg > p.window_depth;
        if wd_dominates && p.window_depth_open {
            self.grads.d_window_depth += d_mu_win;
        } else if cg_dominates
            && ramp_active
            && top.click_guard_raw[k] > 0.0
            && top.click_guard_raw[k] < 1.0
        {
            let sgn = if p.span_tap[k] >= 0.0 { 1.0 } else { -1.0 };
            let d_span_tap_cg = d_mu_win * 4.0 * sgn;
            if p.span_open[k] {
                self.grads.d_ramp_spans_samples[k] += d_span_tap_cg * p.scale * p.taper;
            }
            if p.mu_freeze_open {
                self.grads.d_freeze_mix += -d_span_tap_cg * p.span_hyd[k];
            }
        }

        let d_rraw = d_rwin * top.win_w[k];
        self.d_half_alpha += d_rraw * d_half_v;
        if tau_open {
            let d_tau = d_rraw * d_tau_vread;
            if p.d_open[k] {
                self.grads.d_delay_samples[k] += d_tau * p.scale;
            }
            if p.lfo_d_open[k] {
                self.grads.d_lfo_depths[k] += d_tau * p.scale * p.taper * top.s_lfo[k];
            }
            let src_k = p.lfo_lane_src[k];
            let (s_raw, c_raw) = (top.s_lfo_raw[k], top.c_lfo_raw[k]);
            let beta = if (1..=4).contains(&src_k) {
                let j = usize::from(src_k - 1);
                if p.cb_lfo_skew_open[j] {
                    self.grads.d_cb_lfo_skew[j] += d_tau * p.lfo_d_eff[k] * (2.0 * c_raw * s_raw);
                }
                p.cb_lfo_skew[j]
            } else {
                0.0
            };
            if p.lfo_lane_hz_open[k] && !p.lfo_lane_static[k] {
                let ds_dtheta = c_raw + 2.0 * beta * (c_raw * c_raw - s_raw * s_raw);
                let d_f_lane = d_tau
                    * p.lfo_d_eff[k]
                    * ds_dtheta
                    * TAU
                    * ((tf + p.cb_phase_lead_frames[k]) / p.sr);
                if (1..=4).contains(&src_k) {
                    let j = usize::from(src_k - 1);
                    if p.cb_lfo_hz_open[j] {
                        self.grads.d_cb_lfo_hz[j] += d_f_lane * p.lfo_rate_ratio[k];
                    }
                    if p.lfo_rate_ratio_open[k] {
                        self.grads.d_lfo_rate_ratio[k] += d_f_lane * p.cb_lfo_hz[j];
                    }
                } else {
                    if p.lfo_rate_open {
                        self.grads.d_lfo_rate_hz += d_f_lane * p.lfo_rate_ratio[k];
                    }
                    if p.lfo_rate_ratio_open[k] {
                        self.grads.d_lfo_rate_ratio[k] += d_f_lane * p.lfo_rate_hz;
                    }
                }
            }
            if p.span_open[k] {
                self.grads.d_ramp_spans_samples[k] +=
                    d_tau * p.scale * p.taper * (top.phi_ramp[k] - 0.5);
            }
            if p.ramp_rate_open {
                self.grads.d_ramp_rate_hz += d_tau * p.span_tap[k] * (tf / p.sr);
            }
            if p.mu_freeze_open {
                let lfo_un = p.lfo_d_eff[k] / p.taper.max(1.0e-12);
                self.grads.d_freeze_mix +=
                    -d_tau * (lfo_un * top.s_lfo[k] + p.span_hyd[k] * (top.phi_ramp[k] - 0.5));
            }
        }

        let omt = 1.0 - mu;
        let ac = p.half_alpha * mu * omt;
        let w_taps = [
            -ac * omt,
            omt + ac * (2.0 * omt - mu),
            mu + ac * (2.0 * mu - omt),
            -ac * mu,
        ];
        if t + 1 >= dk && t + 1 - dk < self.adj_w.len() {
            self.adj_w[t + 1 - dk][k] += d_rraw * w_taps[0];
        }
        if t >= dk {
            self.adj_w[t - dk][k] += d_rraw * w_taps[1];
        }
        if t > dk {
            self.adj_w[t - dk - 1][k] += d_rraw * w_taps[2];
        }
        if t >= dk + 2 {
            self.adj_w[t - dk - 2][k] += d_rraw * w_taps[3];
        }
    }

    pub(crate) fn finalize(mut self, fwd: &OpTQuadStepState) -> OpTQuadAdjointGrads {
        let p = &fwd.p;
        self.d_g_loop_eff += self.d_half_alpha * p.d_half_dg_eff;
        if p.mu_freeze_open {
            self.grads.d_freeze_mix += self.d_half_alpha * p.d_half_d_mu;
        }
        self.grads.d_g_loop += self.d_g_loop_eff * p.dg_loop_eff_dg_base;
        let d_max_nu = self.d_g_loop_eff * p.d_g_loop_eff_d_max_nu;
        if d_max_nu != 0.0 {
            let ramp_frac = p.ramp_rate_hz / p.sr;
            for k in 0..4 {
                let w = p.max_nu_arg_ties[k];
                if w > 0.0 {
                    if p.span_open[k] {
                        self.grads.d_ramp_spans_samples[k] += d_max_nu * w * p.scale * ramp_frac;
                    }
                    if p.ramp_rate_open {
                        self.grads.d_ramp_rate_hz += d_max_nu * w * (p.span_hyd[k] / p.sr);
                    }
                }
            }
        }
        if p.scat_open {
            self.grads.d_scat_psi += self.d_theta_scat * p.taper;
        }
        if p.mu_freeze_open {
            self.grads.d_freeze_mix += -self.d_theta_scat * p.scat_psi;
        }
        self.grads.d_r_dc += self.d_r_dc_eff * p.dr_dc_eff;
        self.grads.d_damp_pole += self.d_damp_eff * p.ddamp_eff;
        self.grads
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::super::model::TransportQuadF64;
    use super::super::{
        OpTCbLfoContext, OpTQuadAdjointSlices, eval_op_t_quad_stereo_and_adjoint,
        eval_op_t_quad_stereo_with_cb_lfo_and_adjoint,
    };

    fn assert_rel_fd_1e6(name: &str, ana: f64, fd: f64) {
        let rel = (ana - fd).abs() / ana.abs().max(fd.abs()).max(1.0e-9);
        assert!(
            rel < 1.0e-6,
            "{name} central FD mismatch: ana={ana} fd={fd} rel_err={rel}"
        );
    }

    #[test]
    fn test_op_t_quad_widened_params_and_bound_cb_lfo_central_fd_rel_err_1e6() {
        let n = 480_usize;
        let in_l: Vec<f64> = (0..n).map(|t| 0.45 * ((t as f64) * 0.13).sin()).collect();
        let in_r: Vec<f64> = (0..n).map(|t| -0.35 * ((t as f64) * 0.19).cos()).collect();
        let d_out_l: Vec<f64> = (0..n).map(|t| ((t as f64) * 0.29).cos()).collect();
        let d_out_r: Vec<f64> = (0..n).map(|t| ((t as f64) * 0.17).sin()).collect();
        let obj = |yl: &[f64], yr: &[f64]| -> f64 {
            yl.iter().zip(&d_out_l).map(|(a, b)| a * b).sum::<f64>()
                + yr.iter().zip(&d_out_r).map(|(a, b)| a * b).sum::<f64>()
        };

        // Local free-running lanes with per-lane `lfo_rate_ratio`, negative bipolar `g_loop`, and
        // wide `ramp_rate_hz` in `[-64, +64]`.
        for &ramp_hz in &[-48.0_f64, 48.0_f64] {
            let tq = TransportQuadF64 {
                delay_samples: [7.3, 9.7, 13.2, 17.6],
                ramp_spans_samples: [2.5, 4.1, 1.8, 3.2],
                g_loop: -0.82,
                r_dc: 0.985,
                damp_pole: 0.30,
                lfo_rate_hz: 4.5,
                lfo_rate_ratio: [1.0, 0.55, 1.35, 0.75],
                ramp_rate_hz: ramp_hz,
                lfo_depths: [1.2, 1.1, 1.3, 1.0],
                input_gains: [0.55, 0.42, -0.38, 0.27],
                wet_tap_l: [0.65, 0.22, -0.45, 0.18],
                wet_tap_r: [0.14, -0.58, 0.26, 0.41],
                allpass_g: [0.35, -0.25, 0.40, -0.30],
                allpass_delays: [3, 5, 7, 11],
                lfo_phase_off_q16: [0, 16_384, 32_768, 49_152],
                ramp_phase_off_q16: [0, 32_768, 16_384, 49_152],
                fb_psi: 0.38,
                sigma_knee: 0.60,
                freeze_mix: 0.20,
                window_depth: 0.40,
                scat_psi: 0.32,
                ..Default::default()
            };
            let (_, _, g) = eval_op_t_quad_stereo_and_adjoint(
                &in_l,
                &in_r,
                &tq,
                48_000.0,
                Some(OpTQuadAdjointSlices {
                    d_out_l: &d_out_l,
                    d_out_r: &d_out_r,
                    grad_x_l: None,
                    grad_x_r: None,
                }),
            );
            let eps = 1.0e-5_f64;
            let check = |name: &str, ana: f64, edit: &dyn Fn(&mut TransportQuadF64, f64)| {
                let (mut cp, mut cm) = (tq, tq);
                edit(&mut cp, eps);
                edit(&mut cm, -eps);
                let (pl, pr, _) =
                    eval_op_t_quad_stereo_and_adjoint(&in_l, &in_r, &cp, 48_000.0, None);
                let (ml, mr, _) =
                    eval_op_t_quad_stereo_and_adjoint(&in_l, &in_r, &cm, 48_000.0, None);
                assert_rel_fd_1e6(name, ana, (obj(&pl, &pr) - obj(&ml, &mr)) / (2.0 * eps));
            };
            check("bipolar g_loop < 0", g.d_g_loop, &|c, d| c.g_loop += d);
            check("wide ramp_rate_hz", g.d_ramp_rate_hz, &|c, d| {
                c.ramp_rate_hz += d
            });
            check("lfo_rate_hz", g.d_lfo_rate_hz, &|c, d| c.lfo_rate_hz += d);
            for k in 0..4 {
                check(
                    &format!("lfo_rate_ratio[{k}]"),
                    g.d_lfo_rate_ratio[k],
                    &|c, d| c.lfo_rate_ratio[k] += d,
                );
            }
        }

        // Bound ControlBus Quad-LFO lanes (`lfo_lane_src_packed = 0x4321`) with skew.
        // Interior `lfo_rate_ratio` avoids the discrete `ratio == 1.0` phase-latch threshold.
        let mut tq_bound = TransportQuadF64 {
            delay_samples: [7.3, 9.7, 13.2, 17.6],
            g_loop: -0.65,
            lfo_depths: [0.6, 0.55, 0.70, 0.45],
            lfo_rate_ratio: [1.35, 1.25, 0.75, 0.85],
            lfo_lane_src_packed: 0x4321,
            input_gains: [0.5, 0.4, -0.35, 0.3],
            wet_tap_l: [0.6, 0.2, -0.4, 0.15],
            wet_tap_r: [0.15, -0.5, 0.25, 0.4],
            lfo_phase_off_q16: [0, 16_384, 32_768, 49_152],
            ..Default::default()
        };
        let cb_ctx = OpTCbLfoContext {
            lfo_base_hz: [2.1, 3.7, 5.4, 7.9],
            lfo_skew: [0.35, -0.45, 0.25, -0.30],
            ctrl_stride_frames: 16,
        };
        let (_, _, gb) = eval_op_t_quad_stereo_with_cb_lfo_and_adjoint(
            &in_l,
            &in_r,
            &tq_bound,
            48_000.0,
            Some(OpTQuadAdjointSlices {
                d_out_l: &d_out_l,
                d_out_r: &d_out_r,
                grad_x_l: None,
                grad_x_r: None,
            }),
            &cb_ctx,
        );
        let eps_b = 1.0e-5_f64;
        for j in 0..4 {
            let (mut cp, mut cm) = (cb_ctx, cb_ctx);
            cp.lfo_base_hz[j] += eps_b;
            cm.lfo_base_hz[j] -= eps_b;
            let (pl, pr, _) = eval_op_t_quad_stereo_with_cb_lfo_and_adjoint(
                &in_l, &in_r, &tq_bound, 48_000.0, None, &cp,
            );
            let (ml, mr, _) = eval_op_t_quad_stereo_with_cb_lfo_and_adjoint(
                &in_l, &in_r, &tq_bound, 48_000.0, None, &cm,
            );
            assert_rel_fd_1e6(
                &format!("cb_lfo_hz[{j}]"),
                gb.d_cb_lfo_hz[j],
                (obj(&pl, &pr) - obj(&ml, &mr)) / (2.0 * eps_b),
            );

            let (mut sp, mut sm) = (cb_ctx, cb_ctx);
            sp.lfo_skew[j] += eps_b;
            sm.lfo_skew[j] -= eps_b;
            let (pl, pr, _) = eval_op_t_quad_stereo_with_cb_lfo_and_adjoint(
                &in_l, &in_r, &tq_bound, 48_000.0, None, &sp,
            );
            let (ml, mr, _) = eval_op_t_quad_stereo_with_cb_lfo_and_adjoint(
                &in_l, &in_r, &tq_bound, 48_000.0, None, &sm,
            );
            assert_rel_fd_1e6(
                &format!("cb_lfo_skew[{j}]"),
                gb.d_cb_lfo_skew[j],
                (obj(&pl, &pr) - obj(&ml, &mr)) / (2.0 * eps_b),
            );

            let (mut rp, mut rm) = (tq_bound, tq_bound);
            rp.lfo_rate_ratio[j] += eps_b;
            rm.lfo_rate_ratio[j] -= eps_b;
            let (pl, pr, _) = eval_op_t_quad_stereo_with_cb_lfo_and_adjoint(
                &in_l, &in_r, &rp, 48_000.0, None, &cb_ctx,
            );
            let (ml, mr, _) = eval_op_t_quad_stereo_with_cb_lfo_and_adjoint(
                &in_l, &in_r, &rm, 48_000.0, None, &cb_ctx,
            );
            assert_rel_fd_1e6(
                &format!("bound lfo_rate_ratio[{j}]"),
                gb.d_lfo_rate_ratio[j],
                (obj(&pl, &pr) - obj(&ml, &mr)) / (2.0 * eps_b),
            );
        }

        // Extended `5.0 s` (`190,000`-sample <= `240k`) delay central FD (`rel_err < 1e-6`).
        let n_long = 190_032_usize;
        let mut xl_long = vec![0.0_f64; n_long];
        let mut xr_long = vec![0.0_f64; n_long];
        let mut dl_long = vec![0.0_f64; n_long];
        let mut dr_long = vec![0.0_f64; n_long];
        for t in 0..24 {
            xl_long[t] = 0.5 * ((t as f64) * 0.3).sin();
            xr_long[t] = -0.4 * ((t as f64) * 0.2).cos();
        }
        for t in 189_990..n_long {
            let phase = (t - 189_990) as f64;
            dl_long[t] = (phase * 0.3).cos();
            dr_long[t] = (phase * 0.2).sin();
        }
        tq_bound.delay_samples = [190_005.35, 190_008.25, 190_011.4, 190_014.6];
        tq_bound.lfo_depths = [0.0; 4];
        tq_bound.lfo_lane_src_packed = 0;
        let (_, _, glong) = eval_op_t_quad_stereo_and_adjoint(
            &xl_long,
            &xr_long,
            &tq_bound,
            48_000.0,
            Some(OpTQuadAdjointSlices {
                d_out_l: &dl_long,
                d_out_r: &dr_long,
                grad_x_l: None,
                grad_x_r: None,
            }),
        );
        let eps_l = 1.0e-4_f64;
        let (mut lp, mut lm) = (tq_bound, tq_bound);
        lp.delay_samples[0] += eps_l;
        lm.delay_samples[0] -= eps_l;
        let (pl, pr, _) =
            eval_op_t_quad_stereo_and_adjoint(&xl_long, &xr_long, &lp, 48_000.0, None);
        let (ml, mr, _) =
            eval_op_t_quad_stereo_and_adjoint(&xl_long, &xr_long, &lm, 48_000.0, None);
        let obj_l = |yl: &[f64], yr: &[f64]| -> f64 {
            yl[189_990..]
                .iter()
                .zip(&dl_long[189_990..])
                .map(|(a, b)| a * b)
                .sum::<f64>()
                + yr[189_990..]
                    .iter()
                    .zip(&dr_long[189_990..])
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
        };
        assert!(glong.d_delay_samples[0].abs() > 1.0e-3);
        assert_rel_fd_1e6(
            "190k delay_samples[0]",
            glong.d_delay_samples[0],
            (obj_l(&pl, &pr) - obj_l(&ml, &mr)) / (2.0 * eps_l),
        );
    }
}
