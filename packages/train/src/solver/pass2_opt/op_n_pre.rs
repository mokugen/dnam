//! Native $C^1$ Hermite `Op-N[Pre]` v4.0 (`quantize -> wet blend -> Q0.32 raised-cosine ZOH`)
//! evaluator and exact reverse-time BPTT adjoints matching
//! `dnam_kernels::sona_core::op_n_pre::v4` (`ref[dsp.op-n.bitcrusher.quantizer]`,
//! `ref[dsp.op-n.bitcrusher.zoh-phase]`, `ref[dsp.op-n.bitcrusher.surrogate]`,
//! `ref[train.pipeline.backbone-trajectory-opt]`).

use core::f64::consts::{LN_2, TAU};

use dnam_kernels::{
    OP_N_PRE_BETA_BYPASS_EPS, OP_N_PRE_FULL_PASS_THRESH, OP_N_PRE_MAX_BETA_Q,
    OP_N_PRE_MAX_ZOH_HOLD_DEPTH, OP_N_PRE_MIN_DEADZONE_WIDTH, OP_N_PRE_MIN_RHO_EFF,
    OP_N_PRE_QUANT_CLAMP_F32,
};

/// Hard safety limit enforcing `Op-N[Pre]` quantizer clipping `[-100, 100]`.
const OP_N_CLIP_F64: f64 = OP_N_PRE_QUANT_CLAMP_F32 as f64;
const DEADZONE_WIDTH_F64: f64 = OP_N_PRE_MIN_DEADZONE_WIDTH as f64;
const DEADZONE_EDGE_F64: f64 = 0.5 - 0.5 * DEADZONE_WIDTH_F64;
const DEADZONE_W_HALF_INV_F64: f64 = 2.0 / DEADZONE_WIDTH_F64;
const _: () = assert!(OP_N_CLIP_F64 == 100.0);
const _: () = assert!(DEADZONE_WIDTH_F64 == 1.0 / 4_096.0);

/// Scalar `Op-N[Pre]` v4.0 configuration passed into [`eval_op_n_pre_with_kappa_and_adjoint`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct OpNPreParams {
    pub gamma_bc: f64,
    pub zoh_hold_depth: f64,
    pub kappa_h: f64,
    pub beta_q: f64,
    pub sample_rate_hz: f64,
}

/// Parameter gradients returned by [`eval_op_n_pre_and_adjoint`] and
/// [`eval_op_n_pre_with_kappa_and_adjoint`] (unscaled wrt `N`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OpNPreGrads {
    /// Gradient wrt `op_n_pre_gamma_bc` in `[0.0, 1.0]`.
    pub d_gamma_bc: f64,
    /// Unscaled gradient wrt `op_n_pre_zoh_hold_depth` in `[0.0, 0.9999]`.
    pub d_zoh_hold_depth: f64,
    /// Gradient wrt `op_n_pre_kappa_h` in `[0.0, 1.0]`.
    pub d_kappa_h: f64,
    /// Gradient wrt `op_n_pre_beta_q` in `[0.0, 16.0]`.
    pub d_beta_q: f64,
}

impl OpNPreGrads {
    /// Element-wise accumulation of another channel's gradients into `self`.
    #[inline]
    pub fn accumulate(&mut self, rhs: Self) {
        self.d_gamma_bc += rhs.d_gamma_bc;
        self.d_zoh_hold_depth += rhs.d_zoh_hold_depth;
        self.d_kappa_h += rhs.d_kappa_h;
        self.d_beta_q += rhs.d_beta_q;
    }
}

/// Single-frame forward cache passed into [`OpNPreResolved::step_reverse_frame`].
#[derive(Clone, Copy, Debug)]
pub(super) struct OpNPreFrameSample {
    pub dy: f64,
    pub xt: f64,
    pub ht: f64,
    pub h_prev: f64,
    pub g_clk: f64,
    pub dg_dzh: f64,
}

/// Pre-resolved `Op-N[Pre]` frame-step parameters shared across batch evaluation and
/// frame-interleaved `CausalLoop` execution.
#[derive(Clone, Copy, Debug)]
pub(super) struct OpNPreResolved {
    gamma: f64,
    z_h: f64,
    z_open: bool,
    kappa_h: f64,
    kappa_open: bool,
    z_eff_sharp: f64,
    rho_eff: f64,
    d_rho_dzh: f64,
    clock_active: bool,
    bypass_beta: bool,
    beta_open: bool,
    d_scale: f64,
    delta_step: f64,
}

impl OpNPreResolved {
    #[must_use]
    pub(super) fn new_with_kappa(
        gamma_bc: f64,
        zoh_hold_depth: f64,
        kappa_h: f64,
        beta_q: f64,
        sample_rate_hz: f64,
    ) -> Self {
        let sr = if sample_rate_hz.is_finite() && sample_rate_hz > 0.0 {
            sample_rate_hz
        } else {
            48_000.0
        };
        let rho_vm = 48_000.0 / sr;
        let gamma = if gamma_bc.is_finite() {
            gamma_bc.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let z_max = f64::from(OP_N_PRE_MAX_ZOH_HOLD_DEPTH);
        let z_h = if zoh_hold_depth.is_finite() {
            zoh_hold_depth.clamp(0.0, z_max)
        } else {
            0.0
        };
        let z_open = zoh_hold_depth.is_finite() && zoh_hold_depth >= 0.0 && zoh_hold_depth <= z_max;
        let kappa_c = if kappa_h.is_finite() {
            kappa_h.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let kappa_open = kappa_h.is_finite() && (0.0..=1.0).contains(&kappa_h);
        let z_eff_sharp = z_h + kappa_c * (1.0 - z_h);
        let min_rho = f64::from(OP_N_PRE_MIN_RHO_EFF);
        let rho_raw = (1.0 - z_h) * rho_vm;
        let rho_eff = rho_raw.clamp(min_rho, 1.0);
        let d_rho_dzh = if z_open && rho_raw > min_rho && rho_raw < 1.0 {
            -rho_vm
        } else {
            0.0
        };
        let clock_active = z_h > 0.0 && rho_raw < f64::from(OP_N_PRE_FULL_PASS_THRESH);
        let bypass_beta = !beta_q.is_finite() || beta_q <= f64::from(OP_N_PRE_BETA_BYPASS_EPS);
        let beta = if bypass_beta {
            0.0
        } else {
            beta_q.clamp(0.0, f64::from(OP_N_PRE_MAX_BETA_Q))
        };
        let d_scale = beta.exp2();
        let delta_step = 1.0 / d_scale;
        let beta_open = beta_q.is_finite()
            && beta_q > f64::from(OP_N_PRE_BETA_BYPASS_EPS)
            && beta_q <= f64::from(OP_N_PRE_MAX_BETA_Q);
        Self {
            gamma,
            z_h,
            z_open,
            kappa_h: kappa_c,
            kappa_open,
            z_eff_sharp,
            rho_eff,
            d_rho_dzh,
            clock_active,
            bypass_beta,
            beta_open,
            d_scale,
            delta_step,
        }
    }

    #[inline]
    fn eval_quantize_and_derivs(&self, xt: f64) -> (f64, f64, f64) {
        let x_clip = xt.clamp(-OP_N_CLIP_F64, OP_N_CLIP_F64);
        let in_clip = xt.abs() < OP_N_CLIP_F64;
        if self.bypass_beta {
            (x_clip, if in_clip { 1.0 } else { 0.0 }, 0.0)
        } else {
            let v = x_clip * self.d_scale;
            let k = v.floor();
            let f = v - k;
            let n = if f >= 0.5 { k + 1.0 } else { k };
            let r = (v - n).clamp(-0.5, 0.5);
            let t = ((r.abs() - DEADZONE_EDGE_F64) * DEADZONE_W_HALF_INV_F64).clamp(0.0, 1.0);
            let h = (t * t) * (1.5 - t);
            let sgn_h = if r >= 0.0 { h } else { -h };
            let q = self.delta_step * (n + sgn_h);
            let du_dr = if t > 0.0 && t < 1.0 {
                3.0 * t * (1.0 - t) * DEADZONE_W_HALF_INV_F64
            } else {
                0.0
            };
            let dq_dx = if in_clip { du_dr } else { 0.0 };
            let dq_dbeta = if self.beta_open {
                LN_2 * (x_clip * du_dr - q)
            } else {
                0.0
            };
            (q, dq_dx, dq_dbeta)
        }
    }

    #[inline]
    pub(super) fn step_forward_frame(
        &self,
        t: usize,
        xt: f64,
        held_prev: &mut f64,
    ) -> (f64, f64, f64, f64) {
        let q_wet = if self.gamma <= 0.0 {
            xt
        } else {
            let (q_t, _, _) = self.eval_quantize_and_derivs(xt);
            xt + self.gamma * (q_t - xt)
        };
        if self.gamma <= 0.0 && self.z_h <= 0.0 {
            *held_prev = xt;
            return (xt, xt, 1.0, 0.0);
        }
        let (g_clk, dg_dzh) = if self.clock_active {
            // `OpNPreV4HotState::step_clock_gain` advances phase_q32 *before* reading `cos(phi)`.
            let phi = TAU * ((t + 1) as f64) * self.rho_eff;
            let (sin_p, cos_p) = phi.sin_cos();
            let u = 0.5 * (1.0 + cos_p);
            let w_cos = u * u;
            let u4 = w_cos * w_cos;
            let u8 = u4 * u4;
            let u16 = u8 * u8;
            let w_wrap = u16 * u16;
            let u31 = u16 * u8 * u4 * w_cos * u;
            let w_blend = (1.0 - self.kappa_h) * w_cos + self.kappa_h * w_wrap;
            let g = (1.0 - self.z_eff_sharp) + self.z_eff_sharp * w_blend;
            let dg = if self.z_open {
                let dw_dphi = -((1.0 - self.kappa_h) * u + 16.0 * self.kappa_h * u31) * sin_p;
                (1.0 - self.kappa_h) * (w_blend - 1.0)
                    + self.z_eff_sharp * dw_dphi * TAU * ((t + 1) as f64) * self.d_rho_dzh
            } else {
                0.0
            };
            (g, dg)
        } else {
            (1.0, 0.0)
        };
        let h_t = (1.0 - g_clk) * *held_prev + g_clk * q_wet;
        *held_prev = h_t;
        (h_t, h_t, g_clk, dg_dzh)
    }

    #[inline]
    fn dg_dkappa_from_g_clk(&self, g_clk: f64) -> f64 {
        if !self.clock_active || !self.kappa_open || self.z_eff_sharp <= 0.0 {
            return 0.0;
        }
        let w_blend = ((g_clk - (1.0 - self.z_eff_sharp)) / self.z_eff_sharp).clamp(0.0, 1.0);
        let (w_cos, w_wrap) = if self.kappa_h <= 0.0 {
            (w_blend, w_blend.powi(16))
        } else if self.kappa_h >= 1.0 {
            (w_blend.sqrt().sqrt().sqrt().sqrt(), w_blend)
        } else if w_blend <= 0.0 {
            (0.0, 0.0)
        } else if w_blend >= 1.0 {
            (1.0, 1.0)
        } else {
            let k = self.kappa_h;
            let one_m_k = 1.0 - k;
            let mut x = w_blend.sqrt().sqrt().sqrt().sqrt();
            for _ in 0..8 {
                let x2 = x * x;
                let x4 = x2 * x2;
                let x8 = x4 * x4;
                let x15 = x8 * x4 * x2 * x;
                let f = one_m_k * x + k * (x15 * x) - w_blend;
                let df = one_m_k + 16.0 * k * x15;
                x -= f / df;
            }
            let x2 = x * x;
            let x4 = x2 * x2;
            let x8 = x4 * x4;
            (x, x8 * x8)
        };
        (1.0 - self.z_h) * (w_blend - 1.0) + self.z_eff_sharp * (w_wrap - w_cos)
    }

    #[inline]
    pub(super) fn step_reverse_frame(
        &self,
        frame: OpNPreFrameSample,
        adj_h_next: &mut f64,
        grads: &mut OpNPreGrads,
    ) -> f64 {
        let OpNPreFrameSample {
            dy,
            xt,
            ht: _ht,
            h_prev,
            g_clk,
            dg_dzh,
        } = frame;
        let (q_t, dq_dx, dq_dbeta) = self.eval_quantize_and_derivs(xt);
        let q_wet = if self.gamma <= 0.0 {
            xt
        } else {
            xt + self.gamma * (q_t - xt)
        };
        let adj_h = dy + *adj_h_next;
        grads.d_zoh_hold_depth += adj_h * (q_wet - h_prev) * dg_dzh;
        if self.clock_active && self.kappa_open {
            grads.d_kappa_h += adj_h * (q_wet - h_prev) * self.dg_dkappa_from_g_clk(g_clk);
        }
        *adj_h_next = (1.0 - g_clk) * adj_h;
        let adj_qwet = adj_h * g_clk;
        grads.d_gamma_bc += adj_qwet * (q_t - xt);
        grads.d_beta_q += adj_qwet * self.gamma * dq_dbeta;
        adj_qwet * ((1.0 - self.gamma) + self.gamma * dq_dx)
    }
}

/// Evaluates single-channel `Op-N[Pre]` v4.0 (`quantize -> gamma_bc wet blend -> Q0.32 ZOH`)
/// with `kappa_h = 0.0` and optionally accumulates reverse-time BPTT parameter and input gradients.
pub fn eval_op_n_pre_and_adjoint(
    input: &[f64],
    gamma_bc: f64,
    zoh_hold_depth: f64,
    beta_q: f64,
    sample_rate_hz: f64,
    d_out_opt: Option<&[f64]>,
    grad_in_opt: Option<&mut [f64]>,
) -> (Vec<f64>, OpNPreGrads) {
    eval_op_n_pre_with_kappa_and_adjoint(
        input,
        OpNPreParams {
            gamma_bc,
            zoh_hold_depth,
            kappa_h: 0.0,
            beta_q,
            sample_rate_hz,
        },
        d_out_opt,
        grad_in_opt,
    )
}

/// Evaluates single-channel `Op-N[Pre]` v4.0 (`quantize -> gamma_bc wet blend -> Q0.32 ZOH`)
/// with explicit `kappa_h` hard-hold blend and optionally accumulates reverse-time BPTT gradients.
pub(crate) fn eval_op_n_pre_with_kappa_and_adjoint(
    input: &[f64],
    params: OpNPreParams,
    d_out_opt: Option<&[f64]>,
    mut grad_in_opt: Option<&mut [f64]>,
) -> (Vec<f64>, OpNPreGrads) {
    let n = input.len();
    if n == 0 {
        return (Vec::new(), OpNPreGrads::default());
    }
    let resolved = OpNPreResolved::new_with_kappa(
        params.gamma_bc,
        params.zoh_hold_depth,
        params.kappa_h,
        params.beta_q,
        params.sample_rate_hz,
    );
    let need_adj = d_out_opt.is_some();
    let mut y = vec![0.0_f64; n];
    let mut held_hist = if need_adj {
        Vec::with_capacity(n)
    } else {
        Vec::new()
    };
    let mut g_clk_hist = if need_adj {
        Vec::with_capacity(n)
    } else {
        Vec::new()
    };
    let mut dg_dzh_hist = if need_adj {
        Vec::with_capacity(n)
    } else {
        Vec::new()
    };

    let mut held_prev = 0.0_f64;
    for (t, &xt) in input.iter().enumerate() {
        let (y_t, h_t, g_clk, dg_dzh) = resolved.step_forward_frame(t, xt, &mut held_prev);
        y[t] = y_t;
        if need_adj {
            held_hist.push(h_t);
            g_clk_hist.push(g_clk);
            dg_dzh_hist.push(dg_dzh);
        }
    }

    let mut grads = OpNPreGrads::default();
    if let Some(d_out) = d_out_opt {
        let mut adj_h_next = 0.0_f64;
        for t in (0..n).rev() {
            let h_prev = if t > 0 { held_hist[t - 1] } else { 0.0 };
            let g_in = resolved.step_reverse_frame(
                OpNPreFrameSample {
                    dy: d_out[t],
                    xt: input[t],
                    ht: held_hist[t],
                    h_prev,
                    g_clk: g_clk_hist[t],
                    dg_dzh: dg_dzh_hist[t],
                },
                &mut adj_h_next,
                &mut grads,
            );
            if let Some(gx) = grad_in_opt.as_deref_mut() {
                gx[t] += g_in;
            }
        }
    }

    (y, grads)
}

#[cfg(test)]
mod tests {
    use super::*;
    use dnam_kernels::{OP_N_PRE_MAX_BETA_Q, OpNPreV4Hoisted, OpNPreV4HotState};

    #[test]
    fn test_op_n_pre_vm_kappa_parity_and_4param_central_fd() {
        let n = 160_usize;
        let sr = 96_000.0_f64;
        let x: Vec<f64> = (0..n)
            .map(|t| 0.48 * ((t as f64) * 0.11).sin() + 0.22 * ((t as f64) * 0.27).cos())
            .collect();
        let d_out: Vec<f64> = (0..n).map(|t| ((t as f64) * 0.17).cos()).collect();
        let obj = |v: &[f64]| -> f64 { v.iter().zip(&d_out).map(|(a, b)| a * b).sum() };

        // 1. VM v4 parity across kappa_h in {0.0, 1.0} (wrap points match bit-exactly; soft cos matches).
        for &(gamma, zoh, kappa, beta) in &[(0.75, 0.42, 0.0, 0.0), (0.55, 0.50, 1.0, 2.4)] {
            let (y_v4, _) = eval_op_n_pre_with_kappa_and_adjoint(
                &x,
                OpNPreParams {
                    gamma_bc: gamma,
                    zoh_hold_depth: zoh,
                    kappa_h: kappa,
                    beta_q: beta,
                    sample_rate_hz: 48_000.0,
                },
                None,
                None,
            );
            let mut kern = OpNPreV4HotState::zero();
            let hoisted = OpNPreV4Hoisted::from_params_with_zoh_depth(
                gamma as f32,
                zoh as f32,
                zoh as f32,
                beta as f32,
                1.0,
                kappa as f32,
                1.0,
            );
            let mut max_vm_diff = 0.0_f64;
            for (t, &xt) in x.iter().enumerate() {
                let (yl, _) = kern.step_stereo(xt as f32, xt as f32, &hoisted);
                max_vm_diff = max_vm_diff.max((f64::from(yl) - y_v4[t]).abs());
            }
            assert!(
                max_vm_diff < 5.0e-5,
                "v4 VM parity diff={max_vm_diff} for ({gamma}, {zoh}, {kappa}, {beta})"
            );
        }

        // 2. Exact central-FD checks (< 1e-6) on all 4 Op-N[Pre] parameters + input frames.
        for &(gamma, zoh, kappa, beta, rate) in &[
            (0.65, 0.48, 0.35, 2.75, sr),
            (0.55, 0.62, 0.85, 3.1, 48_000.0),
            (0.70, 0.75, 0.99, 3.5, 48_000.0),
        ] {
            let mut gx = vec![0.0_f64; n];
            let (_, g) = eval_op_n_pre_with_kappa_and_adjoint(
                &x,
                OpNPreParams {
                    gamma_bc: gamma,
                    zoh_hold_depth: zoh,
                    kappa_h: kappa,
                    beta_q: beta,
                    sample_rate_hz: rate,
                },
                Some(&d_out),
                Some(&mut gx),
            );

            let eps = 1.0e-7_f64;
            let eval_obj = |gm: f64, zh: f64, kp: f64, bt: f64| -> f64 {
                obj(&eval_op_n_pre_with_kappa_and_adjoint(
                    &x,
                    OpNPreParams {
                        gamma_bc: gm,
                        zoh_hold_depth: zh,
                        kappa_h: kp,
                        beta_q: bt,
                        sample_rate_hz: rate,
                    },
                    None,
                    None,
                )
                .0)
            };
            let fd_g = (eval_obj(gamma + eps, zoh, kappa, beta)
                - eval_obj(gamma - eps, zoh, kappa, beta))
                / (2.0 * eps);
            let fd_z = (eval_obj(gamma, zoh + eps, kappa, beta)
                - eval_obj(gamma, zoh - eps, kappa, beta))
                / (2.0 * eps);
            let fd_k = (eval_obj(gamma, zoh, kappa + eps, beta)
                - eval_obj(gamma, zoh, kappa - eps, beta))
                / (2.0 * eps);
            let fd_b = (eval_obj(gamma, zoh, kappa, beta + eps)
                - eval_obj(gamma, zoh, kappa, beta - eps))
                / (2.0 * eps);

            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[43] += eps;
            xm[43] -= eps;
            let fd_x43 = (obj(&eval_op_n_pre_with_kappa_and_adjoint(
                &xp,
                OpNPreParams {
                    gamma_bc: gamma,
                    zoh_hold_depth: zoh,
                    kappa_h: kappa,
                    beta_q: beta,
                    sample_rate_hz: rate,
                },
                None,
                None,
            )
            .0) - obj(&eval_op_n_pre_with_kappa_and_adjoint(
                &xm,
                OpNPreParams {
                    gamma_bc: gamma,
                    zoh_hold_depth: zoh,
                    kappa_h: kappa,
                    beta_q: beta,
                    sample_rate_hz: rate,
                },
                None,
                None,
            )
            .0)) / (2.0 * eps);

            for (name, ana, fd) in [
                ("gamma_bc", g.d_gamma_bc, fd_g),
                ("zoh_hold_depth", g.d_zoh_hold_depth, fd_z),
                ("kappa_h", g.d_kappa_h, fd_k),
                ("beta_q", g.d_beta_q, fd_b),
                ("x43", gx[43], fd_x43),
            ] {
                let scale = ana.abs().max(fd.abs()).max(1.0e-3);
                assert!(
                    (ana - fd).abs() < 1.0e-6 * scale,
                    "rate={rate} kappa={kappa} {name}: ana={ana} fd={fd}"
                );
            }
            assert!(g.d_zoh_hold_depth.abs() > 1.0e-4);
            assert!(g.d_kappa_h.abs() > 1.0e-4);
        }
        let _ = OP_N_PRE_MAX_BETA_Q;
    }

    #[test]
    fn test_pass2_optimizes_zoh_quantizer_lpf_dry_blend_and_lti_bypass() {
        use super::super::super::pass1_probe::{Pass1ProbeConfig, run_pass1_probe_with_hint};
        use super::super::{Pass2OptConfig, run_pass2_optimize};
        use crate::runner::TrainRunner;
        use crate::solver::model::StereoTrainingPairs;

        let sr = 48_000.0;
        let n = 2_048_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let p = (t as f64) / sr * TAU;
                0.35 * (240.0 * p).sin()
                    + 0.25 * (970.0 * p).cos()
                    + 0.18 * (2_350.0 * p).sin()
                    + 0.12 * (5_100.0 * p).cos()
            })
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|t| {
                let p = (t as f64) / sr * TAU;
                0.32 * (310.0 * p).cos()
                    + 0.24 * (1_180.0 * p).sin()
                    + 0.16 * (2_820.0 * p).cos()
                    + 0.11 * (4_700.0 * p).sin()
            })
            .collect();

        // Synthetic ZOH (12 kHz) + 4-bit quantizer + 8 kHz 2-pole SVF LPF + 20% dry blend.
        let mut kern = OpNPreV4HotState::zero();
        let hoisted =
            OpNPreV4Hoisted::from_params_with_zoh_depth(1.0, 0.75, 0.75, 4.0, 1.0, 1.0, 1.0);
        let g = (core::f64::consts::PI * 8_000.0 / sr).tan();
        let a1 = 1.0 / (1.0 + g * (g + core::f64::consts::SQRT_2));
        let a2 = g * a1;
        let a3 = g * a2;
        let (mut s1_l, mut s2_l, mut s1_r, mut s2_r) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        let mut tgt_l = Vec::with_capacity(n);
        let mut tgt_r = Vec::with_capacity(n);
        for t in 0..n {
            let (zl, zr) = kern.step_stereo(in_l[t] as f32, in_r[t] as f32, &hoisted);
            let step_svf = |u: f64, s1: &mut f64, s2: &mut f64| -> f64 {
                let v3 = u - *s2;
                let v1 = a1 * *s1 + a2 * v3;
                let v2 = *s2 + a2 * *s1 + a3 * v3;
                *s1 = 2.0 * v1 - *s1;
                *s2 = 2.0 * v2 - *s2;
                v2
            };
            let wl = step_svf(f64::from(zl), &mut s1_l, &mut s2_l);
            let wr = step_svf(f64::from(zr), &mut s1_r, &mut s2_r);
            tgt_l.push(0.2 * in_l[t] + 0.8 * wl);
            tgt_r.push(0.2 * in_r[t] + 0.8 * wr);
        }

        let runner = TrainRunner::cpu();
        let p1 = run_pass1_probe_with_hint(
            &in_l,
            &in_r,
            &tgt_l,
            &tgt_r,
            Pass1ProbeConfig {
                sample_rate_hz: sr,
                max_fir_taps: 32,
                max_kautz_pairs: 8,
                hint: None,
            },
        )
        .unwrap();
        let mut model = p1.model;
        assert!(
            model.op_n_pre_zoh_hold_depth > 0.5,
            "expected smoothed ZOH telemetry detection, got zoh={}",
            model.op_n_pre_zoh_hold_depth
        );
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };
        let rep = run_pass2_optimize(
            &runner,
            &mut model,
            &pairs,
            Pass2OptConfig {
                num_prescreen_seeds: 8,
                max_epochs: 12,
                diminishing_patience: 4,
                sample_rate_hz: sr,
                warmup_frames: 64,
                active_quads: 4,
                qat_polish_steps: 2,
                adamw_steps: 40,
                ssbroyden_block_iters: 25,
                ..Pass2OptConfig::default()
            },
            None,
        )
        .unwrap();
        assert!(
            rep.best_phase_lock_db < -24.0,
            "ZOH+LPF+dry phase_lock_db={} (zoh={}, kappa={}, gamma={}, beta={})",
            rep.best_phase_lock_db,
            model.op_n_pre_zoh_hold_depth,
            model.op_n_pre_kappa_h,
            model.op_n_pre_gamma_bc,
            model.op_n_pre_beta_q
        );

        // Pure LTI 8 kHz LPF must NOT trigger Op-N[Pre] either in Pass 1 or Pass 2.
        let (mut ls1_l, mut ls2_l, mut ls1_r, mut ls2_r) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        let mut lti_l = Vec::with_capacity(n);
        let mut lti_r = Vec::with_capacity(n);
        for t in 0..n {
            let step = |u: f64, s1: &mut f64, s2: &mut f64| -> f64 {
                let v3 = u - *s2;
                let v1 = a1 * *s1 + a2 * v3;
                let v2 = *s2 + a2 * *s1 + a3 * v3;
                *s1 = 2.0 * v1 - *s1;
                *s2 = 2.0 * v2 - *s2;
                v2
            };
            lti_l.push(step(in_l[t], &mut ls1_l, &mut ls2_l));
            lti_r.push(step(in_r[t], &mut ls1_r, &mut ls2_r));
        }
        let lti_p1 = run_pass1_probe_with_hint(
            &in_l,
            &in_r,
            &lti_l,
            &lti_r,
            Pass1ProbeConfig {
                sample_rate_hz: sr,
                max_fir_taps: 32,
                max_kautz_pairs: 8,
                hint: None,
            },
        )
        .unwrap();
        assert_eq!(lti_p1.model.op_n_pre_zoh_hold_depth, 0.0);
        assert_eq!(lti_p1.model.op_n_pre_kappa_h, 0.0);
        assert_eq!(lti_p1.model.op_n_pre_gamma_bc, 0.0);
        assert_eq!(lti_p1.model.op_n_pre_beta_q, 0.0);
    }
}
