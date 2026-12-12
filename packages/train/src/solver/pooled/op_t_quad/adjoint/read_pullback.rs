//! Delay-line fractional read pullback (`pullback_r_win_lane`) and `finalize` reduction for
//! [`super::OpTQuadReverseState`].

use core::f64::consts::TAU;

use super::super::OpTQuadAdjointGrads;
use super::super::forward::OpTQuadStepState;
use super::OpTQuadReverseState;

impl OpTQuadReverseState {
    pub(super) fn pullback_r_win_lane(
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
        let top = &fwd.frame_at(t).top;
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
                self.accum_lfo_freq_grad(p, k, d_f_lane);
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
