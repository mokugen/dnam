//! Double-precision (`f64`) front-end `D_0` dynamic sensing & shared stereo Log-Knee VCA
//! (`D0FrontHot` isomorphism) forward evaluator and exact reverse-mode BPTT adjoint (`ADR-0030`,
//! `ref[dsp.router.ballistic-envelope-bank]`, `ref[dsp.router.stereo-link-detector]`,
//! `ref[train.isomorphism.zero-ulp-parity]`).

use dnam_kernels::{LOG_VCA_MAX_OCT, LOG_VCA_MIN_OCT, MAX_PARALRU_R_F32};

use crate::solver::model::UnifiedTemporalRouteF64;

use super::strip_bptt::eval_vca_for_front_d0_f64;

const DEFAULT_D0_TAU_REL_INV_HZ: f64 = 20.0;

/// Recursive 4-lane envelope detector state for front-end `D_0` (`f64`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct D0FrontStateF64 {
    /// Four 1-pole contractive envelope detector states at `f_{s,vm}`.
    pub env_state: [f64; 4],
}

/// Hydrated continuous-time front-end `D_0` parameters at host rate `f_{s,vm}`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct D0FrontParamsF64 {
    /// Left stereo key mix weights `[-4.0, 4.0]`.
    pub sense_in_l: [f64; 4],
    /// Right stereo key mix weights `[-4.0, 4.0]`.
    pub sense_in_r: [f64; 4],
    /// Clamped linear threshold `theta_lin >= 0.0`.
    pub theta_lin: f64,
    /// Clamped knee width `c_knee > 0.0` (defaults to `1.0` when wire `<= 0.0`).
    pub c_knee: f64,
    /// Clamped log-scale offset `[-40.0, 40.0]`.
    pub l_scale: f64,
    /// Clamped VCA slope `[-4.0, 4.0]`.
    pub slope: f64,
    /// Clamped effective makeup bias `[-5.0, 4.0]` octaves (`sense_vca_params[4]` after `slot 30`).
    pub b_makeup: f64,
    /// Raw continuous-time `tau_rel_inv_hz` (`sense_vca_params[5]`).
    pub raw_tau_inv: f64,
    /// Effective `tau_inv_hz` (`20.0` fallback when `raw_tau_inv <= 0` and any key weight active).
    pub tau_inv_eff: f64,
    /// ZOH-hydrated 1-pole release coefficient `1 - exp(-tau_inv_eff / f_{s,vm})`.
    pub alpha: f64,
    /// Host sample rate in Hz.
    pub fs_vm_hz: f64,
    /// `true` when `raw_tau_inv` is strictly inside `(0.0, 4_096.0)` and `alpha < MAX_PARALRU_R_F32`.
    pub tau_grad_open: bool,
    /// `true` when `c_knee` came from an explicit positive parameter rather than `1.0` fallback.
    pub c_knee_open: bool,
    /// `true` when any key weight, VCA slope, or makeup gain is nonzero (`false` => `0-ULP` skip).
    pub active: bool,
}

/// Exact parameter gradients wrt `UnifiedTemporalRouteF64`'s front-end `D_0` fields.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct D0FrontGradsF64 {
    /// Gradients wrt `sense_in_l[0..4]`.
    pub d_sense_in_l: [f64; 4],
    /// Gradients wrt `sense_in_r[0..4]`.
    pub d_sense_in_r: [f64; 4],
    /// Gradients wrt `sense_vca_params[0..6]` (`[theta_lin, c_knee, l_scale, slope, b_makeup, tau_inv]`).
    pub d_sense_vca_params: [f64; 6],
}

impl D0FrontGradsF64 {
    /// Accumulates `other` into `self`.
    pub fn add_assign(&mut self, other: &Self) {
        for k in 0..4 {
            self.d_sense_in_l[k] += other.d_sense_in_l[k];
            self.d_sense_in_r[k] += other.d_sense_in_r[k];
        }
        for k in 0..6 {
            self.d_sense_vca_params[k] += other.d_sense_vca_params[k];
        }
    }
}

/// Per-frame forward tape for front-end `D_0` reverse-mode BPTT.
#[derive(Clone, Copy, Debug, Default)]
pub struct D0FrontFrameTapeF64 {
    /// Stereo input frame `[x_L, x_R]` entering front-end `D_0`.
    pub x_lr: [f64; 2],
    /// Pre-step 4-lane envelope detector state.
    pub env_prev: [f64; 4],
    /// Signed 4-lane detector projection `u_k`.
    pub u_k: [f64; 4],
    /// Max-linked scalar detector envelope `e_link`.
    pub e_link: f64,
    /// Winning lane index (`0..4`) of `e_link`.
    pub max_lane: u8,
    /// `true` when at least one lane envelope exceeded zero.
    pub has_active_max: bool,
}

impl D0FrontParamsF64 {
    /// Hydrates front-end `D_0` parameters from `route` at `sample_rate_hz` matching
    /// `dnam_vm::graph::d0_front::D0FrontHot::from_raw_fp16`.
    #[must_use]
    pub fn from_route(route: &UnifiedTemporalRouteF64, sample_rate_hz: f64) -> Self {
        let fs = if sample_rate_hz.is_finite() && sample_rate_hz > 0.0 {
            sample_rate_hz
        } else {
            48_000.0
        };
        let mut sense_in_l = [0.0_f64; 4];
        let mut sense_in_r = [0.0_f64; 4];
        let mut any_sense = false;
        for k in 0..4 {
            let wl = if route.sense_in_l[k].is_finite() {
                route.sense_in_l[k].clamp(-4.0, 4.0)
            } else {
                0.0
            };
            let wr = if route.sense_in_r[k].is_finite() {
                route.sense_in_r[k].clamp(-4.0, 4.0)
            } else {
                0.0
            };
            if wl != 0.0 || wr != 0.0 {
                any_sense = true;
            }
            sense_in_l[k] = wl;
            sense_in_r[k] = wr;
        }
        let vp = &route.sense_vca_params;
        let theta_lin = if vp[0].is_finite() {
            vp[0].clamp(0.0, 65_504.0)
        } else {
            0.0
        };
        let c_knee_open = vp[1].is_finite() && vp[1] > 1.0e-6 && vp[1] < 65_504.0;
        let c_knee = if vp[1].is_finite() && vp[1] > 0.0 {
            vp[1].clamp(1.0e-6, 65_504.0)
        } else {
            1.0
        };
        let l_scale = if vp[2].is_finite() {
            vp[2].clamp(-40.0, 40.0)
        } else {
            0.0
        };
        let slope = if vp[3].is_finite() {
            vp[3].clamp(-4.0, 4.0)
        } else {
            0.0
        };
        let b_makeup = if vp[4].is_finite() {
            vp[4].clamp(f64::from(LOG_VCA_MIN_OCT), f64::from(LOG_VCA_MAX_OCT))
        } else {
            0.0
        };
        let raw_tau_inv = if vp[5].is_finite() {
            vp[5].clamp(0.0, 4_096.0)
        } else {
            0.0
        };
        let tau_inv_eff = if raw_tau_inv > 0.0 {
            raw_tau_inv
        } else if any_sense {
            DEFAULT_D0_TAU_REL_INV_HZ
        } else {
            0.0
        };
        let max_r = f64::from(MAX_PARALRU_R_F32);
        let alpha_unclamped = if tau_inv_eff > 0.0 {
            1.0 - (-tau_inv_eff / fs).exp()
        } else {
            0.0
        };
        let alpha = alpha_unclamped.clamp(0.0, max_r);
        let tau_grad_open = vp[5].is_finite()
            && vp[5] > 0.0
            && vp[5] < 4_096.0
            && alpha_unclamped > 0.0
            && alpha_unclamped < max_r;
        let active = any_sense || slope != 0.0 || b_makeup != 0.0;
        Self {
            sense_in_l,
            sense_in_r,
            theta_lin,
            c_knee,
            l_scale,
            slope,
            b_makeup,
            raw_tau_inv,
            tau_inv_eff,
            alpha,
            fs_vm_hz: fs,
            tau_grad_open,
            c_knee_open,
            active,
        }
    }
}

/// Steps one `1x` host frame through front-end `D_0` (`0-ULP` pass-through when `!params.active`).
#[inline]
pub fn step_d0_front_forward_f64(
    params: &D0FrontParamsF64,
    x_lr: [f64; 2],
    state: &mut D0FrontStateF64,
    tape_opt: Option<&mut D0FrontFrameTapeF64>,
) -> [f64; 2] {
    if !params.active {
        if let Some(t) = tape_opt {
            *t = D0FrontFrameTapeF64 {
                x_lr,
                ..D0FrontFrameTapeF64::default()
            };
        }
        return x_lr;
    }
    let env_prev = state.env_state;
    let one_m_a = 1.0 - params.alpha;
    let mut u_k = [0.0_f64; 4];
    let mut e_link = 0.0_f64;
    let mut max_lane = 0_u8;
    let mut has_active_max = false;
    for k in 0..4 {
        let u = params.sense_in_l[k] * x_lr[0] + params.sense_in_r[k] * x_lr[1];
        u_k[k] = u;
        let e_next = one_m_a * env_prev[k] + params.alpha * u.abs();
        state.env_state[k] = if e_next == 0.0 { 0.0 } else { e_next };
        if e_next > e_link {
            e_link = e_next;
            max_lane = k as u8;
            has_active_max = true;
        }
    }
    if let Some(t) = tape_opt {
        *t = D0FrontFrameTapeF64 {
            x_lr,
            env_prev,
            u_k,
            e_link,
            max_lane,
            has_active_max,
        };
    }
    if params.slope == 0.0 && params.b_makeup == 0.0 {
        return x_lr;
    }
    let vca = eval_vca_for_front_d0_f64(
        e_link,
        params.theta_lin,
        params.c_knee,
        params.l_scale,
        params.slope,
        params.b_makeup,
    );
    [vca.g * x_lr[0], vca.g * x_lr[1]]
}

/// Exact reverse-mode pullback of [`step_d0_front_forward_f64`] for one frame.
#[inline]
pub fn step_d0_front_reverse_f64(
    params: &D0FrontParamsF64,
    tape: &D0FrontFrameTapeF64,
    adj_out_lr: [f64; 2],
    adj_env_state: &mut [f64; 4],
    grads: &mut D0FrontGradsF64,
) -> [f64; 2] {
    if !params.active {
        return adj_out_lr;
    }
    let (mut adj_x_l, mut adj_x_r) = if params.slope == 0.0 && params.b_makeup == 0.0 {
        (adj_out_lr[0], adj_out_lr[1])
    } else {
        let vca = eval_vca_for_front_d0_f64(
            tape.e_link,
            params.theta_lin,
            params.c_knee,
            params.l_scale,
            params.slope,
            params.b_makeup,
        );
        let adj_g = adj_out_lr[0] * tape.x_lr[0] + adj_out_lr[1] * tape.x_lr[1];
        if params.theta_lin > 0.0 && params.theta_lin < 65_504.0 {
            grads.d_sense_vca_params[0] += adj_g * vca.dg_dtheta;
        }
        if params.c_knee_open {
            grads.d_sense_vca_params[1] += adj_g * vca.dg_dcknee;
        }
        if params.l_scale > -40.0 && params.l_scale < 40.0 {
            grads.d_sense_vca_params[2] += adj_g * vca.dg_dlscale;
        }
        if params.slope > -4.0 && params.slope < 4.0 {
            grads.d_sense_vca_params[3] += adj_g * vca.dg_dslope;
        }
        if params.b_makeup > f64::from(LOG_VCA_MIN_OCT)
            && params.b_makeup < f64::from(LOG_VCA_MAX_OCT)
        {
            grads.d_sense_vca_params[4] += adj_g * vca.dg_dbmakeup;
        }
        if tape.has_active_max {
            adj_env_state[usize::from(tape.max_lane)] += adj_g * vca.dg_de;
        }
        (adj_out_lr[0] * vca.g, adj_out_lr[1] * vca.g)
    };

    let one_m_a = 1.0 - params.alpha;
    let mut adj_alpha = 0.0_f64;
    let mut next_adj_env = [0.0_f64; 4];
    for k in 0..4 {
        let ae = adj_env_state[k];
        if ae == 0.0 {
            continue;
        }
        let u = tape.u_k[k];
        let mag = u.abs();
        next_adj_env[k] = ae * one_m_a;
        adj_alpha += ae * (mag - tape.env_prev[k]);
        let sgn = if u > 0.0 {
            1.0
        } else if u < 0.0 {
            -1.0
        } else {
            0.0
        };
        let adj_u = ae * params.alpha * sgn;
        if params.sense_in_l[k] > -4.0 && params.sense_in_l[k] < 4.0 {
            grads.d_sense_in_l[k] += adj_u * tape.x_lr[0];
        }
        if params.sense_in_r[k] > -4.0 && params.sense_in_r[k] < 4.0 {
            grads.d_sense_in_r[k] += adj_u * tape.x_lr[1];
        }
        adj_x_l += adj_u * params.sense_in_l[k];
        adj_x_r += adj_u * params.sense_in_r[k];
    }
    *adj_env_state = next_adj_env;
    if params.tau_grad_open && adj_alpha != 0.0 {
        let dalpha_dtau = (1.0 - params.alpha) / params.fs_vm_hz;
        grads.d_sense_vca_params[5] += adj_alpha * dalpha_dtau;
    }
    [adj_x_l, adj_x_r]
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;
    use dnam_vm::graph::d0_front::D0FrontHot;
    use dnam_vm::math::{f32_to_fp16, fp16_to_f32};

    use super::*;

    #[test]
    fn test_d0_front_idle_0ulp_vm_parity_and_central_fd() {
        let sr = 48_000.0;
        let idle = UnifiedTemporalRouteF64::default();
        let p_idle = D0FrontParamsF64::from_route(&idle, sr);
        assert!(!p_idle.active);
        let mut st = D0FrontStateF64::default();
        let y_idle = step_d0_front_forward_f64(&p_idle, [0.37, -0.41], &mut st, None);
        assert_eq!(y_idle[0].to_bits(), 0.37_f64.to_bits());
        assert_eq!(y_idle[1].to_bits(), (-0.41_f64).to_bits());

        let mut route = UnifiedTemporalRouteF64 {
            sense_in_l: [0.85, -0.4, 0.25, 0.1],
            sense_in_r: [0.65, 0.35, -0.3, 0.2],
            sense_vca_params: [0.05, 0.125, -3.25, 0.75, 0.25, 45.0],
            ..UnifiedTemporalRouteF64::default()
        };
        // Snap to fp16 so f64 vs VM D0FrontHot comparison has identical wire inputs.
        for v in &mut route.sense_in_l {
            *v = f64::from(fp16_to_f32(f32_to_fp16(*v as f32)));
        }
        for v in &mut route.sense_in_r {
            *v = f64::from(fp16_to_f32(f32_to_fp16(*v as f32)));
        }
        for v in &mut route.sense_vca_params {
            *v = f64::from(fp16_to_f32(f32_to_fp16(*v as f32)));
        }

        let mut vm_d0 = D0FrontHot::from_raw_fp16(
            route.sense_in_l.map(|v| f32_to_fp16(v as f32)),
            route.sense_in_r.map(|v| f32_to_fp16(v as f32)),
            route.sense_vca_params.map(|v| f32_to_fp16(v as f32)),
            sr,
        );
        let p = D0FrontParamsF64::from_route(&route, sr);
        let n = 128;
        let in_l: Vec<f64> = (0..n)
            .map(|i| 0.55 * (TAU * 310.0 * (i as f64) / sr).sin())
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|i| 0.45 * (TAU * 520.0 * (i as f64) / sr).cos())
            .collect();
        let adj_l: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.17 + 0.3).sin()).collect();
        let adj_r: Vec<f64> = (0..n).map(|i| -((i as f64) * 0.23 + 0.1).cos()).collect();

        let mut st_f64 = D0FrontStateF64::default();
        let mut tapes = vec![D0FrontFrameTapeF64::default(); n];
        let mut cic = [0.0_f32; 4];
        for i in 0..n {
            let y64 =
                step_d0_front_forward_f64(&p, [in_l[i], in_r[i]], &mut st_f64, Some(&mut tapes[i]));
            let (yl32, yr32) = vm_d0.step_frame(in_l[i] as f32, in_r[i] as f32, 0.0625, &mut cic);
            assert!((y64[0] - f64::from(yl32)).abs() < 2.0e-4);
            assert!((y64[1] - f64::from(yr32)).abs() < 2.0e-4);
        }

        let mut adj_env = [0.0_f64; 4];
        let mut grads = D0FrontGradsF64::default();
        let mut adj_in = vec![[0.0_f64; 2]; n];
        for i in (0..n).rev() {
            adj_in[i] = step_d0_front_reverse_f64(
                &p,
                &tapes[i],
                [adj_l[i], adj_r[i]],
                &mut adj_env,
                &mut grads,
            );
        }

        let eval_loss = |cand_r: &UnifiedTemporalRouteF64, xl: &[f64], xr: &[f64]| -> f64 {
            let cp = D0FrontParamsF64::from_route(cand_r, sr);
            let mut cst = D0FrontStateF64::default();
            let mut acc = 0.0;
            for i in 0..n {
                let y = step_d0_front_forward_f64(&cp, [xl[i], xr[i]], &mut cst, None);
                acc += y[0] * adj_l[i] + y[1] * adj_r[i];
            }
            acc
        };
        let eps = 1.0e-6;
        for k in 0..4 {
            let (mut rp, mut rm) = (route, route);
            rp.sense_in_l[k] += eps;
            rm.sense_in_l[k] -= eps;
            let fd = (eval_loss(&rp, &in_l, &in_r) - eval_loss(&rm, &in_l, &in_r)) / (2.0 * eps);
            let rel = (grads.d_sense_in_l[k] - fd).abs() / fd.abs().max(1.0e-7);
            assert!(rel < 1.0e-6, "sense_in_l[{k}] rel={rel}");
        }
        for k in 0..6 {
            let (mut rp, mut rm) = (route, route);
            rp.sense_vca_params[k] += eps;
            rm.sense_vca_params[k] -= eps;
            let fd = (eval_loss(&rp, &in_l, &in_r) - eval_loss(&rm, &in_l, &in_r)) / (2.0 * eps);
            let rel = (grads.d_sense_vca_params[k] - fd).abs() / fd.abs().max(1.0e-7);
            assert!(
                rel < 1.0e-6,
                "sense_vca_params[{k}] ana={} fd={fd} rel={rel}",
                grads.d_sense_vca_params[k]
            );
        }
        for i in [5_usize, 37, 99] {
            let mut xlp = in_l.clone();
            let mut xlm = in_l.clone();
            xlp[i] += eps;
            xlm[i] -= eps;
            let fd =
                (eval_loss(&route, &xlp, &in_r) - eval_loss(&route, &xlm, &in_r)) / (2.0 * eps);
            let rel = (adj_in[i][0] - fd).abs() / fd.abs().max(1.0e-7);
            assert!(rel < 1.0e-6, "adj_in[{i}][0] rel={rel}");
        }
    }
}
