//! Double-precision (`f64`) `PooledBusP` (`T1` `5 Hz` DC blocker + `6`-stage stereo `H1` Hilbert
//! all-pass lattice + `4x Q0.32` quadrature phasors + `3`-basis stereo carrier projection) forward
//! step and exact reverse-mode BPTT adjoint (`ADR-0030`, `ref[dsp.op-m.hilbert.lattice]`,
//! `ref[dsp.crossbar.top-of-frame]`).

mod t1_plus;

use core::f64::consts::TAU;

use dnam_kernels::{
    HILBERT_H1_STAGES, compute_t1_dc_blocker_coeffs_clamped, interpolate_hilbert_h1_alphas_f64,
};
use dnam_vm::graph::pooled_bus::compute_phasor_inc_1x_and_core;

use crate::solver::model::PooledBusPF64;

pub use t1_plus::T1PlusStateF64;
use t1_plus::{T1PlusParamsF64, T1PlusSubRec};

const INV_Q32_TAU_F64: f64 = TAU / 4_294_967_296.0;

/// Recursive `f64` state of `PooledBusP` carried across subsamples and chunk boundaries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PooledPStateF64 {
    /// `T1` `5 Hz` DC blocker previous input `[L, R]`.
    pub dc_prev_x: [f64; 2],
    /// `T1` `5 Hz` DC blocker previous output `[L, R]`.
    pub dc_prev_y: [f64; 2],
    /// `6`-stage stereo `H1` TDF-II delay cells `s0` `[stage][i_l, q_l, i_r, q_r]`.
    pub h1_s0: [[f64; 4]; HILBERT_H1_STAGES],
    /// `6`-stage stereo `H1` TDF-II delay cells `s1` `[stage][i_l, q_l, i_r, q_r]`.
    pub h1_s1: [[f64; 4]; HILBERT_H1_STAGES],
    /// `1`-subsample `Q`-branch delay `[q_l, q_r]`.
    pub h1_q_prev: [f64; 2],
    /// `4x Q0.32` quadrature phasor phase accumulators.
    pub phasor_phase: [u32; 4],
    /// Monotonic core-subsample counter used for smooth `f64` `phasor_freq_hz` differentiation.
    pub phasor_sub_step: u64,
    /// `T1+` analytic dual-octave sub-harmonic tracker state.
    pub t1_plus: T1PlusStateF64,
}

impl Default for PooledPStateF64 {
    fn default() -> Self {
        Self {
            dc_prev_x: [0.0; 2],
            dc_prev_y: [0.0; 2],
            h1_s0: [[0.0; 4]; HILBERT_H1_STAGES],
            h1_s1: [[0.0; 4]; HILBERT_H1_STAGES],
            h1_q_prev: [0.0; 2],
            phasor_phase: [0; 4],
            phasor_sub_step: 0,
            t1_plus: T1PlusStateF64::default(),
        }
    }
}

/// Exact parameter gradients for `PooledBusPF64`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PooledPGradsF64 {
    /// Gradient wrt `pooled_p.crossbar_op_gains[0]` (`op_p_gain`).
    pub d_op_p_gain: f64,
    /// Gradient wrt `pooled_p.op_p_fc_trk_log2_hz`.
    pub d_op_p_fc_trk_log2_hz: f64,
    /// Gradient wrt `pooled_p.op_p_alpha_oct`.
    pub d_op_p_alpha_oct: f64,
    /// Gradient wrt `pooled_p.op_p_beta_oc2`.
    pub d_op_p_beta_oc2: f64,
    /// Gradient wrt `pooled_p.phasor_freq_hz[4]`.
    pub d_phasor_freq_hz: [f64; 4],
    /// Gradient wrt `pooled_p.carrier_basis_w[3][4]`.
    pub d_carrier_basis_w: [[f64; 4]; 3],
    /// Gradient wrt `pooled_p.phasor_stereo_phase[4]`.
    pub d_phasor_stereo_phase: [f64; 4],
}

impl PooledPGradsF64 {
    /// Accumulates `rhs` into `self` in canonical field order.
    pub fn add_assign(&mut self, rhs: &Self) {
        self.d_op_p_gain += rhs.d_op_p_gain;
        self.d_op_p_fc_trk_log2_hz += rhs.d_op_p_fc_trk_log2_hz;
        self.d_op_p_alpha_oct += rhs.d_op_p_alpha_oct;
        self.d_op_p_beta_oc2 += rhs.d_op_p_beta_oc2;
        for j in 0..4 {
            self.d_phasor_freq_hz[j] += rhs.d_phasor_freq_hz[j];
        }
        for r in 0..3 {
            for j in 0..4 {
                self.d_carrier_basis_w[r][j] += rhs.d_carrier_basis_w[r][j];
            }
        }
        for j in 0..4 {
            self.d_phasor_stereo_phase[j] += rhs.d_phasor_stereo_phase[j];
        }
    }
}

/// Resolved `PooledBusP` parameters for one evaluation run.
#[derive(Clone, Copy, Debug)]
pub struct PooledPParamsF64 {
    /// Whether `PooledBusP` is active (`op_p_gain > 0` or any non-zero phasor increment).
    pub active: bool,
    /// `T1` `5 Hz` DC blocker feedback pole at `f_s_core`.
    pub dc_pole: f64,
    /// `T1` `5 Hz` DC blocker feedforward gain `0.5 * (1 + dc_pole)`.
    pub dc_gain: f64,
    /// `6`-stage `I`-branch Hilbert all-pass coefficients at `f_s_core`.
    pub alpha_i: [f64; HILBERT_H1_STAGES],
    /// `6`-stage `Q`-branch Hilbert all-pass coefficients at `f_s_core`.
    pub alpha_q: [f64; HILBERT_H1_STAGES],
    /// Core-rate `Q0.32` phase increments for the 4 quadrature phasors.
    pub inc_core: [u32; 4],
    /// Initial `Q0.32` phases for the 4 quadrature phasors.
    pub init_phase: [u32; 4],
    /// Smooth `f64` per-subsample radian increments `TAU * freq_hz / f_s_core`.
    pub phase_inc_rad: [f64; 4],
    /// `TAU / f_s_core` when `freq_hz[j]` lies inside `(-0.49 * fs, 0.49 * fs)`, else `0.0`.
    pub d_inc_dfreq: [f64; 4],
    /// Stereo phase offset cosines `[4]`.
    pub st_cos: [f64; 4],
    /// Stereo phase offset sines `[4]`.
    pub st_sin: [f64; 4],
    /// Whether each stereo phase offset lies strictly inside `(-pi, pi)`.
    pub st_open: [bool; 4],
    /// `3 x 4` carrier basis projection weights.
    pub basis_w: [[f64; 4]; 3],
    /// Clamped pooled `P` carrier output gain `[0.0, 4.0]`.
    pub op_p_gain: f64,
    /// Whether `op_p_gain` lies strictly inside `(0.0, 4.0)`.
    pub op_p_gain_open: bool,
    pub(crate) t1_params: T1PlusParamsF64,
}

impl PooledPParamsF64 {
    /// Resolves `PooledBusP` parameters from [`PooledBusPF64`], `host_rate_hz`, and `m_core`.
    #[must_use]
    pub fn from_model(p: &PooledBusPF64, host_rate_hz: f64, m_core: usize) -> Self {
        let f_s_core = host_rate_hz * (m_core as f64);
        let max_freq = 0.49 * host_rate_hz.max(44_100.0);
        let tau_over_fs_core = TAU / f_s_core;
        let (ai_f32, aq_f32) = interpolate_hilbert_h1_alphas_f64(f_s_core);
        let (dc_pole_f32, dc_gain_f32) = compute_t1_dc_blocker_coeffs_clamped(f_s_core);
        let op_p_raw = p.crossbar_op_gains[0];
        let op_p_gain = if op_p_raw.is_finite() {
            op_p_raw.clamp(0.0, 4.0)
        } else {
            0.0
        };
        let op_p_gain_open = op_p_raw.is_finite() && op_p_raw > 0.0 && op_p_raw < 4.0;
        let mut inc_core = [0_u32; 4];
        let mut phase_inc_rad = [0.0_f64; 4];
        let mut d_inc_dfreq = [0.0_f64; 4];
        let mut st_cos = [1.0_f64; 4];
        let mut st_sin = [0.0_f64; 4];
        let mut st_open = [false; 4];
        for j in 0..4 {
            let (_, ic) =
                compute_phasor_inc_1x_and_core(p.phasor_freq_hz[j] as f32, host_rate_hz, m_core);
            inc_core[j] = ic;
            let f_raw = p.phasor_freq_hz[j];
            let f_eff = if f_raw.is_finite() {
                f_raw.clamp(-max_freq, max_freq)
            } else {
                0.0
            };
            phase_inc_rad[j] = f_eff * tau_over_fs_core;
            d_inc_dfreq[j] = if f_raw.is_finite() && f_raw > -max_freq && f_raw < max_freq {
                tau_over_fs_core
            } else {
                0.0
            };
            let st_raw = p.phasor_stereo_phase[j];
            let st = if st_raw.is_finite() {
                st_raw.clamp(-core::f64::consts::PI, core::f64::consts::PI)
            } else {
                0.0
            };
            let (s, c) = st.sin_cos();
            st_sin[j] = s;
            st_cos[j] = c;
            st_open[j] = st_raw.is_finite()
                && st_raw > -core::f64::consts::PI
                && st_raw < core::f64::consts::PI;
        }
        let active =
            op_p_gain > 0.0 || inc_core != [0; 4] || phase_inc_rad.iter().any(|&v| v != 0.0);
        Self {
            active,
            dc_pole: f64::from(dc_pole_f32),
            dc_gain: f64::from(dc_gain_f32),
            alpha_i: ai_f32.map(f64::from),
            alpha_q: aq_f32.map(f64::from),
            inc_core,
            init_phase: p.phasor_init_phase_q32,
            phase_inc_rad,
            d_inc_dfreq,
            st_cos,
            st_sin,
            st_open,
            basis_w: p.carrier_basis_w,
            op_p_gain,
            op_p_gain_open,
            t1_params: T1PlusParamsF64::from_model(p, f_s_core),
        }
    }

    /// Creates initial [`PooledPStateF64`] with configured `init_phase`.
    #[must_use]
    pub fn initial_state(&self) -> PooledPStateF64 {
        PooledPStateF64 {
            phasor_phase: self.init_phase,
            ..PooledPStateF64::default()
        }
    }
}

/// Per-subsample forward trace record for exact reverse BPTT of [`PooledPStateF64`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PooledPSubRec {
    pub sub_step: u64,
    pub i_lr: [f64; 2],
    pub q_lr: [f64; 2],
    pub cos_l: [f64; 4],
    pub sin_l: [f64; 4],
    pub t1_rec: T1PlusSubRec,
}

impl PooledPStateF64 {
    /// Steps `PooledBusP` forward by one core subsample (`T1` DC -> `H1` Hilbert -> `T1+`
    /// sub-octave tracker -> `3`-basis stereo carrier projection), returning
    /// `(p_car_lr[2][4], sub_inject_lr[2], rec)`.
    #[inline]
    pub(crate) fn step_forward_sub(
        &mut self,
        params: &PooledPParamsF64,
        u_core_lr: [f64; 2],
    ) -> ([[f64; 4]; 2], [f64; 2], PooledPSubRec) {
        if !params.active {
            return ([[0.0; 4]; 2], [0.0; 2], PooledPSubRec::default());
        }
        let sub_step = self.phasor_sub_step;
        self.phasor_sub_step = self.phasor_sub_step.wrapping_add(1);
        // 1. T1 5 Hz DC blocker
        let mut dc_lr = [0.0_f64; 2];
        for ch in 0..2 {
            let y = params.dc_gain * (u_core_lr[ch] - self.dc_prev_x[ch])
                + params.dc_pole * self.dc_prev_y[ch];
            self.dc_prev_x[ch] = u_core_lr[ch];
            self.dc_prev_y[ch] = y;
            dc_lr[ch] = y;
        }
        // 2. 6-stage stereo H1 Hilbert all-pass lattice
        let mut v = [dc_lr[0], dc_lr[0], dc_lr[1], dc_lr[1]];
        for stage in 0..HILBERT_H1_STAGES {
            let a = [
                params.alpha_i[stage],
                params.alpha_q[stage],
                params.alpha_i[stage],
                params.alpha_q[stage],
            ];
            let s0 = self.h1_s0[stage];
            let s1 = self.h1_s1[stage];
            let mut y = [0.0_f64; 4];
            for k in 0..4 {
                y[k] = a[k] * v[k] + s1[k];
                self.h1_s1[stage][k] = s0[k];
                self.h1_s0[stage][k] = a[k] * y[k] - v[k];
            }
            v = y;
        }
        let i_lr = [v[0], v[2]];
        let q_lr = self.h1_q_prev;
        self.h1_q_prev = [v[1], v[3]];

        // 3. T1+ analytic sub-harmonic tracker
        let (t1_vec, t1_rec) = self.t1_plus.step_forward(&params.t1_params, i_lr, q_lr);

        // 4. 4x quadrature phasors (smooth f64 angle + Q0.32 state mirror) + 3-basis carrier + T1+
        let mut cos_l = [0.0_f64; 4];
        let mut sin_l = [0.0_f64; 4];
        let mut p_car = [[0.0_f64; 4]; 2];
        let k_f = sub_step as f64;
        for j in 0..4 {
            let ang =
                f64::from(params.init_phase[j]) * INV_Q32_TAU_F64 + k_f * params.phase_inc_rad[j];
            let (sl, cl) = ang.sin_cos();
            self.phasor_phase[j] = self.phasor_phase[j].wrapping_add(params.inc_core[j]);
            cos_l[j] = cl;
            sin_l[j] = sl;
            let cr = cl * params.st_cos[j] - sl * params.st_sin[j];
            let sr = sl * params.st_cos[j] + cl * params.st_sin[j];
            let w0 = params.basis_w[0][j];
            let w1 = params.basis_w[1][j];
            let w2 = params.basis_w[2][j];
            p_car[0][j] =
                params.op_p_gain * (w0 * i_lr[0] * cl + w1 * q_lr[0] * sl + w2 * sl + t1_vec[j]);
            p_car[1][j] =
                params.op_p_gain * (w0 * i_lr[1] * cr + w1 * q_lr[1] * sr + w2 * sr + t1_vec[j]);
        }
        let sub_common = params.op_p_gain * (t1_vec[0] + t1_vec[1] + t1_vec[3]);
        (
            p_car,
            [sub_common, sub_common],
            PooledPSubRec {
                sub_step,
                i_lr,
                q_lr,
                cos_l,
                sin_l,
                t1_rec,
            },
        )
    }

    /// Exact reverse-mode step matching [`Self::step_forward_sub`], updating `adj_state` and
    /// `grads` and returning `adj_u_core_lr`.
    #[inline]
    pub(crate) fn step_reverse_sub(
        adj_state: &mut Self,
        params: &PooledPParamsF64,
        rec: &PooledPSubRec,
        adj_p_car: [[f64; 4]; 2],
        adj_sub_inject: [f64; 2],
        grads: &mut PooledPGradsF64,
    ) -> [f64; 2] {
        if !params.active {
            return [0.0; 2];
        }
        let mut adj_i = [0.0_f64; 2];
        let mut adj_q = [0.0_f64; 2];
        let mut adj_t1_vec = [0.0_f64; 4];
        let g = params.op_p_gain;
        let t1v = rec.t1_rec.t1_vec;
        let k_f = rec.sub_step as f64;

        let a_sub = adj_sub_inject[0] + adj_sub_inject[1];
        if params.op_p_gain_open {
            grads.d_op_p_gain += a_sub * (t1v[0] + t1v[1] + t1v[3]);
        }
        adj_t1_vec[0] += a_sub * g;
        adj_t1_vec[1] += a_sub * g;
        adj_t1_vec[3] += a_sub * g;

        for j in 0..4 {
            let cl = rec.cos_l[j];
            let sl = rec.sin_l[j];
            let cr = cl * params.st_cos[j] - sl * params.st_sin[j];
            let sr = sl * params.st_cos[j] + cl * params.st_sin[j];
            let w0 = params.basis_w[0][j];
            let w1 = params.basis_w[1][j];
            let w2 = params.basis_w[2][j];
            let sum_l = w0 * rec.i_lr[0] * cl + w1 * rec.q_lr[0] * sl + w2 * sl + t1v[j];
            let sum_r = w0 * rec.i_lr[1] * cr + w1 * rec.q_lr[1] * sr + w2 * sr + t1v[j];
            let al = adj_p_car[0][j];
            let ar = adj_p_car[1][j];
            if params.op_p_gain_open {
                grads.d_op_p_gain += al * sum_l + ar * sum_r;
            }
            let gl = g * al;
            let gr = g * ar;
            adj_t1_vec[j] += gl + gr;
            grads.d_carrier_basis_w[0][j] += gl * (rec.i_lr[0] * cl) + gr * (rec.i_lr[1] * cr);
            grads.d_carrier_basis_w[1][j] += gl * (rec.q_lr[0] * sl) + gr * (rec.q_lr[1] * sr);
            grads.d_carrier_basis_w[2][j] += gl * sl + gr * sr;

            adj_i[0] += gl * w0 * cl;
            adj_q[0] += gl * w1 * sl;
            adj_i[1] += gr * w0 * cr;
            adj_q[1] += gr * w1 * sr;

            let d_cl = gl * w0 * rec.i_lr[0];
            let d_sl = gl * (w1 * rec.q_lr[0] + w2);
            let d_cr = gr * w0 * rec.i_lr[1];
            let d_sr = gr * (w1 * rec.q_lr[1] + w2);
            let d_ang = (-d_cl * sl + d_sl * cl) + (-d_cr * sr + d_sr * cr);
            if params.d_inc_dfreq[j] != 0.0 {
                grads.d_phasor_freq_hz[j] += d_ang * k_f * params.d_inc_dfreq[j];
            }
            if params.st_open[j] {
                grads.d_phasor_stereo_phase[j] += -d_cr * sr + d_sr * cr;
            }
        }

        // Reverse T1+ sub-harmonic tracker
        let (ai_t1, aq_t1, [d_fc_trk, d_alpha_oct, d_beta_oc2]) = T1PlusStateF64::step_reverse(
            &mut adj_state.t1_plus,
            &params.t1_params,
            &rec.t1_rec,
            adj_t1_vec,
        );
        grads.d_op_p_fc_trk_log2_hz += d_fc_trk;
        grads.d_op_p_alpha_oct += d_alpha_oct;
        grads.d_op_p_beta_oc2 += d_beta_oc2;
        adj_i[0] += ai_t1[0];
        adj_i[1] += ai_t1[1];
        adj_q[0] += aq_t1[0];
        adj_q[1] += aq_t1[1];

        // Reverse Q 1-subsample delay: q_lr = old h1_q_prev; new h1_q_prev = [v[1], v[3]]
        let mut adj_v = [
            adj_i[0],
            adj_state.h1_q_prev[0],
            adj_i[1],
            adj_state.h1_q_prev[1],
        ];
        adj_state.h1_q_prev = adj_q;

        // Reverse 6-stage H1 all-pass lattice:
        // y = a * v + s1; s1_next = s0; s0_next = a * y - v
        for stage in (0..HILBERT_H1_STAGES).rev() {
            let a = [
                params.alpha_i[stage],
                params.alpha_q[stage],
                params.alpha_i[stage],
                params.alpha_q[stage],
            ];
            let adj_s0_next = adj_state.h1_s0[stage];
            let adj_s1_next = adj_state.h1_s1[stage];
            let mut prev_adj_v = [0.0_f64; 4];
            for k in 0..4 {
                let adj_y = adj_v[k] + a[k] * adj_s0_next[k];
                prev_adj_v[k] = a[k] * adj_y - adj_s0_next[k];
                adj_state.h1_s0[stage][k] = adj_s1_next[k];
                adj_state.h1_s1[stage][k] = adj_y;
            }
            adj_v = prev_adj_v;
        }

        let adj_dc = [adj_v[0] + adj_v[1], adj_v[2] + adj_v[3]];
        // Reverse T1 DC blocker: y = g*(x - prev_x) + p*prev_y; prev_x_next = x; prev_y_next = y
        let mut adj_u = [0.0_f64; 2];
        for ch in 0..2 {
            let adj_y = adj_dc[ch] + adj_state.dc_prev_y[ch];
            adj_u[ch] = params.dc_gain * adj_y + adj_state.dc_prev_x[ch];
            adj_state.dc_prev_x[ch] = -params.dc_gain * adj_y;
            adj_state.dc_prev_y[ch] = params.dc_pole * adj_y;
        }
        adj_u
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pooled_p_bptt_central_fd_all_params_and_input() {
        let p = PooledBusPF64 {
            op_p_fc_trk_log2_hz: 7.9,
            op_p_alpha_oct: 0.45,
            op_p_beta_oc2: 0.30,
            crossbar_op_gains: [0.75, 0.0],
            phasor_freq_hz: [18.5, 42.25, 0.0, 95.5],
            phasor_init_phase_q32: [0x1000_0000, 0x3500_0000, 0, 0x7000_0000],
            phasor_stereo_phase: [0.4, -0.6, 0.25, 1.1],
            carrier_basis_w: [
                [0.3, -0.2, 0.15, 0.25],
                [-0.1, 0.35, 0.2, -0.15],
                [0.4, 0.1, -0.25, 0.3],
            ],
            ..PooledBusPF64::default()
        };
        let n = 64_usize;
        let u: Vec<[f64; 2]> = (0..n)
            .map(|t| [((t as f64) * 0.17).sin(), ((t as f64) * 0.23).cos()])
            .collect();
        let w: Vec<[[f64; 4]; 2]> = (0..n)
            .map(|t| {
                core::array::from_fn(|ch| {
                    core::array::from_fn(|j| ((t as f64) * 0.11 + (ch * 4 + j) as f64).sin())
                })
            })
            .collect();

        let eval_obj = |pm: &PooledBusPF64, inp: &[[f64; 2]]| -> f64 {
            let pr = PooledPParamsF64::from_model(pm, 48_000.0, 2);
            let mut st = pr.initial_state();
            let mut acc = 0.0;
            for (t, &ut) in inp.iter().enumerate() {
                let (car, sub_inj, _) = st.step_forward_sub(&pr, ut);
                acc += 0.25 * (sub_inj[0] + sub_inj[1]);
                for ch in 0..2 {
                    for j in 0..4 {
                        acc += car[ch][j] * w[t][ch][j];
                    }
                }
            }
            acc
        };

        let pr = PooledPParamsF64::from_model(&p, 48_000.0, 2);
        let mut st = pr.initial_state();
        let mut recs = Vec::with_capacity(n);
        for &ut in &u {
            let (_, _, r) = st.step_forward_sub(&pr, ut);
            recs.push(r);
        }
        let mut adj_st = PooledPStateF64::default();
        let mut grads = PooledPGradsF64::default();
        let mut adj_u = vec![[0.0; 2]; n];
        for t in (0..n).rev() {
            adj_u[t] = PooledPStateF64::step_reverse_sub(
                &mut adj_st,
                &pr,
                &recs[t],
                w[t],
                [0.25, 0.25],
                &mut grads,
            );
        }

        let eps = 1.0e-7;
        let mut pp = p;
        let mut pm = p;
        pp.crossbar_op_gains[0] += eps;
        pm.crossbar_op_gains[0] -= eps;
        let fd_g = (eval_obj(&pp, &u) - eval_obj(&pm, &u)) / (2.0 * eps);
        assert!(
            (grads.d_op_p_gain - fd_g).abs() < 1.0e-7 * grads.d_op_p_gain.abs().max(1.0),
            "d_op_p_gain mismatch: ana={} fd={}",
            grads.d_op_p_gain,
            fd_g
        );

        for r in 0..3 {
            for j in 0..4 {
                let mut pp = p;
                let mut pm = p;
                pp.carrier_basis_w[r][j] += eps;
                pm.carrier_basis_w[r][j] -= eps;
                let fd = (eval_obj(&pp, &u) - eval_obj(&pm, &u)) / (2.0 * eps);
                let ana = grads.d_carrier_basis_w[r][j];
                assert!(
                    (ana - fd).abs() < 1.0e-7 * ana.abs().max(1.0),
                    "basis_w[{r}][{j}]: ana={ana} fd={fd}"
                );
            }
        }
        for j in 0..4 {
            let mut pp = p;
            let mut pm = p;
            pp.phasor_stereo_phase[j] += eps;
            pm.phasor_stereo_phase[j] -= eps;
            let fd = (eval_obj(&pp, &u) - eval_obj(&pm, &u)) / (2.0 * eps);
            let ana = grads.d_phasor_stereo_phase[j];
            assert!(
                (ana - fd).abs() < 1.0e-7 * ana.abs().max(1.0),
                "st_phase[{j}]: ana={ana} fd={fd}"
            );

            let mut fp = p;
            let mut fm = p;
            fp.phasor_freq_hz[j] += eps;
            fm.phasor_freq_hz[j] -= eps;
            let fd_f = (eval_obj(&fp, &u) - eval_obj(&fm, &u)) / (2.0 * eps);
            let ana_f = grads.d_phasor_freq_hz[j];
            assert!(
                (ana_f - fd_f).abs() < 1.0e-7 * ana_f.abs().max(1.0),
                "phasor_freq_hz[{j}]: ana={ana_f} fd={fd_f}"
            );
        }
        let eps_nl = 1.0e-6;
        for (name, ana, mutate) in [
            (
                "op_p_fc_trk_log2_hz",
                grads.d_op_p_fc_trk_log2_hz,
                (|x: &mut PooledBusPF64, d: f64| x.op_p_fc_trk_log2_hz += d)
                    as fn(&mut PooledBusPF64, f64),
            ),
            ("op_p_alpha_oct", grads.d_op_p_alpha_oct, |x, d| {
                x.op_p_alpha_oct += d
            }),
            ("op_p_beta_oc2", grads.d_op_p_beta_oc2, |x, d| {
                x.op_p_beta_oc2 += d
            }),
        ] {
            let mut pp = p;
            let mut pm = p;
            mutate(&mut pp, eps_nl);
            mutate(&mut pm, -eps_nl);
            let fd = (eval_obj(&pp, &u) - eval_obj(&pm, &u)) / (2.0 * eps_nl);
            let rel = (ana - fd).abs() / ana.abs().max(fd.abs()).max(1.0e-6);
            assert!(rel < 1.0e-7, "{name}: ana={ana} fd={fd} rel={rel:.3e}");
        }
        let mut up = u.clone();
        let mut um = u.clone();
        up[19][0] += eps;
        um[19][0] -= eps;
        let fd_u = (eval_obj(&p, &up) - eval_obj(&p, &um)) / (2.0 * eps);
        assert!(
            (adj_u[19][0] - fd_u).abs() < 1.0e-7 * adj_u[19][0].abs().max(1.0),
            "adj_u[19][0]: ana={} fd={fd_u}",
            adj_u[19][0]
        );
    }
}
