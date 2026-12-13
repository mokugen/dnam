//! Double-precision (`f64`) `T1+` analytic dual-octave sub-harmonic tracker forward step and
//! exact reverse-mode BPTT adjoint matching `dnam_kernels::T1PlusKernel` (`ADR-0030`,
//! `ref[dsp.op-m.tracker.toggle-sheet]`, `ref[dsp.crossbar.top-of-frame]`).

use core::f64::consts::TAU;

use dnam_kernels::{
    MAX_PARALRU_R_F32, compute_t1_dc_blocker_coeffs_clamped, tracker_crosses_branch_cut_f32,
};

use crate::solver::model::PooledBusPF64;

const LOG2_10_F64: f64 = 3.321_928_094_887_362_6;
/// Matches `dnam_kernels::modal_and_transport::op_p::t1_plus::T1_PLUS_SILENCE_R2` (`-120 dBFS`).
const T1_PLUS_SILENCE_R2_F64: f64 = 1.0e-12;

/// Recursive `f64` state of `T1+` carried across subsamples and chunk boundaries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct T1PlusStateF64 {
    /// Pitch-tracker I-channel LPF state.
    pub trk_lpf_i: f64,
    /// Pitch-tracker Q-channel LPF state.
    pub trk_lpf_q: f64,
    /// Envelope DC blocker state for Octavia.
    pub env_dc: f64,
    /// Previous unit-circle tracker real coordinate (for branch-cut sheet toggle).
    pub prev_u_re: f64,
    /// Previous unit-circle tracker imaginary coordinate.
    pub prev_u_im: f64,
    /// Previous `-1` octave unit-circle real coordinate.
    pub prev_w1_re: f64,
    /// Previous `-1` octave unit-circle imaginary coordinate.
    pub prev_w1_im: f64,
    /// `-1` octave Riemann sheet sign (`+1.0` or `-1.0`).
    pub sheet: f64,
    /// `-2` octave Riemann sheet sign (`+1.0` or `-1.0`).
    pub sheet2: f64,
    /// Valid flag (`0` when previous frame fell below silence gate).
    pub prev_valid: u32,
}

impl Default for T1PlusStateF64 {
    fn default() -> Self {
        Self {
            trk_lpf_i: 0.0,
            trk_lpf_q: 0.0,
            env_dc: 0.0,
            prev_u_re: 1.0,
            prev_u_im: 0.0,
            prev_w1_re: 1.0,
            prev_w1_im: 0.0,
            sheet: 1.0,
            sheet2: 1.0,
            prev_valid: 0,
        }
    }
}

/// Resolved `T1+` parameters at `f_s_core`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct T1PlusParamsF64 {
    pub pole_trk: f64,
    pub dpole_dlog2: f64,
    pub pole_env_dc: f64,
    pub alpha_oct: f64,
    pub alpha_oct_open: bool,
    pub beta_oc2: f64,
    pub beta_oc2_open: bool,
}

impl T1PlusParamsF64 {
    #[must_use]
    pub(crate) fn from_model(p: &PooledBusPF64, f_s_core_hz: f64) -> Self {
        let log2_open = p.op_p_fc_trk_log2_hz.is_finite()
            && p.op_p_fc_trk_log2_hz > LOG2_10_F64
            && p.op_p_fc_trk_log2_hz < 14.0;
        let log2_trk = if p.op_p_fc_trk_log2_hz.is_finite() {
            p.op_p_fc_trk_log2_hz.clamp(LOG2_10_F64, 14.0)
        } else {
            7.643_856_189_774_724
        };
        let fc_trk = 2.0_f64.powf(log2_trk);
        let max_r = f64::from(MAX_PARALRU_R_F32);
        let arg = -TAU * fc_trk / f_s_core_hz;
        let raw_pole = arg.exp();
        let pole_trk = raw_pole.clamp(0.0, max_r);
        let dpole_dlog2 = if log2_open && raw_pole > 0.0 && raw_pole < max_r {
            pole_trk * arg * core::f64::consts::LN_2
        } else {
            0.0
        };
        let (dc_pole_f32, _) = compute_t1_dc_blocker_coeffs_clamped(f_s_core_hz);
        let alpha_oct_open =
            p.op_p_alpha_oct.is_finite() && p.op_p_alpha_oct > 0.0 && p.op_p_alpha_oct < 2.0;
        let alpha_oct = if p.op_p_alpha_oct.is_finite() {
            p.op_p_alpha_oct.clamp(0.0, 2.0)
        } else {
            0.0
        };
        let beta_oc2_open =
            p.op_p_beta_oc2.is_finite() && p.op_p_beta_oc2 > 0.0 && p.op_p_beta_oc2 < 2.0;
        let beta_oc2 = if p.op_p_beta_oc2.is_finite() {
            p.op_p_beta_oc2.clamp(0.0, 2.0)
        } else {
            0.0
        };
        Self {
            pole_trk,
            dpole_dlog2,
            pole_env_dc: f64::from(dc_pole_f32),
            alpha_oct,
            alpha_oct_open,
            beta_oc2,
            beta_oc2_open,
        }
    }
}

/// Per-subsample `T1+` forward record for exact reverse BPTT.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct T1PlusSubRec {
    pub prev_trk_i: f64,
    pub prev_trk_q: f64,
    pub i_mid: f64,
    pub q_mid: f64,
    pub trk_i: f64,
    pub octavia_diff: f64,
    pub soft_sq: f64,
    pub active_r2: bool,
    pub u_re: f64,
    pub u_im: f64,
    pub sub1_cos: f64,
    pub sub1_sin: f64,
    pub sub2_cos: f64,
    pub sub2_sin: f64,
    pub t1_vec: [f64; 4],
}

#[inline]
fn half_angle_unit(u_re: f64, u_im: f64) -> (f64, f64) {
    if u_re >= 0.0 {
        let c = (0.5 * (1.0 + u_re)).max(0.0).sqrt();
        let s = if c > 0.0 { u_im / (2.0 * c) } else { 0.0 };
        (c, s)
    } else {
        let s_mag = (0.5 * (1.0 - u_re)).max(0.0).sqrt();
        let s = if u_im < 0.0 { -s_mag } else { s_mag };
        let c = if s_mag > 0.0 {
            u_im.abs() / (2.0 * s_mag)
        } else {
            0.0
        };
        (c, s)
    }
}

impl T1PlusStateF64 {
    /// Steps `T1+` forward by one core subsample, returning `([t1[0], t1[2], t1[4], t1[6]], rec)`.
    #[inline]
    pub(crate) fn step_forward(
        &mut self,
        params: &T1PlusParamsF64,
        i_lr: [f64; 2],
        q_lr: [f64; 2],
    ) -> ([f64; 4], T1PlusSubRec) {
        let prev_trk_i = self.trk_lpf_i;
        let prev_trk_q = self.trk_lpf_q;
        let i_mid = 0.5 * (i_lr[0] + i_lr[1]);
        let q_mid = 0.5 * (q_lr[0] + q_lr[1]);
        let g_trk = 1.0 - params.pole_trk;
        self.trk_lpf_i = params.pole_trk * self.trk_lpf_i + g_trk * i_mid;
        self.trk_lpf_q = params.pole_trk * self.trk_lpf_q + g_trk * q_mid;

        let abs_ti = self.trk_lpf_i.abs();
        self.env_dc = params.pole_env_dc * self.env_dc + (1.0 - params.pole_env_dc) * abs_ti;
        let octavia_diff = abs_ti - self.env_dc;
        let octavia = params.alpha_oct * octavia_diff;

        let r2 = self.trk_lpf_i * self.trk_lpf_i + self.trk_lpf_q * self.trk_lpf_q;
        if !r2.is_finite() || r2 < T1_PLUS_SILENCE_R2_F64 {
            self.prev_valid = 0;
            let t1_vec = [0.0, 0.0, 0.0, octavia];
            return (
                t1_vec,
                T1PlusSubRec {
                    prev_trk_i,
                    prev_trk_q,
                    i_mid,
                    q_mid,
                    trk_i: self.trk_lpf_i,
                    octavia_diff,
                    soft_sq: 0.0,
                    active_r2: false,
                    t1_vec,
                    ..T1PlusSubRec::default()
                },
            );
        }

        let r = r2.sqrt();
        let inv_r = 1.0 / r;
        let u_re = (self.trk_lpf_i * inv_r).clamp(-1.0, 1.0);
        let u_im = (self.trk_lpf_q * inv_r).clamp(-1.0, 1.0);

        if self.prev_valid != 0
            && tracker_crosses_branch_cut_f32(
                self.prev_u_re as f32,
                self.prev_u_im as f32,
                u_re as f32,
                u_im as f32,
            )
        {
            self.sheet = -self.sheet;
        }
        let (c1, s1) = half_angle_unit(u_re, u_im);
        let sub1_cos = self.sheet * c1;
        let sub1_sin = self.sheet * s1;

        if self.prev_valid != 0
            && tracker_crosses_branch_cut_f32(
                self.prev_w1_re as f32,
                self.prev_w1_im as f32,
                sub1_cos as f32,
                sub1_sin as f32,
            )
        {
            self.sheet2 = -self.sheet2;
        }
        let (c2, s2) = half_angle_unit(sub1_cos, sub1_sin);
        let sub2_cos = self.sheet2 * c2;
        let sub2_sin = self.sheet2 * s2;

        self.prev_u_re = u_re;
        self.prev_u_im = u_im;
        self.prev_w1_re = sub1_cos;
        self.prev_w1_im = sub1_sin;
        self.prev_valid = 1;

        let d_re = u_re * u_re - u_im * u_im;
        let u_sq = (2.0 * sub1_sin).clamp(-1.0, 1.0);
        let soft_sq = r * u_sq * (1.5 - 0.5 * u_sq * u_sq);
        let t1_vec = [
            sub1_cos * r,
            sub2_cos * r,
            d_re * r,
            octavia + params.beta_oc2 * soft_sq,
        ];
        (
            t1_vec,
            T1PlusSubRec {
                prev_trk_i,
                prev_trk_q,
                i_mid,
                q_mid,
                trk_i: self.trk_lpf_i,
                octavia_diff,
                soft_sq,
                active_r2: true,
                u_re,
                u_im,
                sub1_cos,
                sub1_sin,
                sub2_cos,
                sub2_sin,
                t1_vec,
            },
        )
    }

    /// Exact reverse-mode step matching [`Self::step_forward`], updating `adj_state` and
    /// returning `(adj_i_lr, adj_q_lr, [d_fc_trk_log2_hz, d_alpha_oct, d_beta_oc2])`.
    #[inline]
    pub(crate) fn step_reverse(
        adj_state: &mut Self,
        params: &T1PlusParamsF64,
        rec: &T1PlusSubRec,
        adj_t1_vec: [f64; 4],
    ) -> ([f64; 2], [f64; 2], [f64; 3]) {
        let mut adj_ti = adj_state.trk_lpf_i;
        let mut adj_tq = adj_state.trk_lpf_q;
        let mut adj_edc = adj_state.env_dc;

        // Octavia term: alpha_oct * (|trk_i| - env_dc)
        let a6 = adj_t1_vec[3];
        let d_alpha_oct = if params.alpha_oct_open {
            a6 * rec.octavia_diff
        } else {
            0.0
        };
        let d_beta_oc2 = if params.beta_oc2_open && rec.active_r2 {
            a6 * rec.soft_sq
        } else {
            0.0
        };
        adj_edc += -a6 * params.alpha_oct;
        let sgn_ti = if rec.trk_i > 0.0 {
            1.0
        } else if rec.trk_i < 0.0 {
            -1.0
        } else {
            0.0
        };
        let adj_abs_ti = a6 * params.alpha_oct + (1.0 - params.pole_env_dc) * adj_edc;
        adj_ti += adj_abs_ti * sgn_ti;
        adj_state.env_dc = params.pole_env_dc * adj_edc;

        if rec.active_r2 {
            let ur = rec.u_re;
            let ui = rec.u_im;
            // t1[0] = r * sub1_cos (m = 0.5)
            let a0 = adj_t1_vec[0];
            adj_ti += a0 * (rec.sub1_cos * ur + 0.5 * rec.sub1_sin * ui);
            adj_tq += a0 * (rec.sub1_cos * ui - 0.5 * rec.sub1_sin * ur);

            // t1[1] = r * sub2_cos (m = 0.25)
            let a2 = adj_t1_vec[1];
            adj_ti += a2 * (rec.sub2_cos * ur + 0.25 * rec.sub2_sin * ui);
            adj_tq += a2 * (rec.sub2_cos * ui - 0.25 * rec.sub2_sin * ur);

            // t1[2] = r * (u_re^2 - u_im^2) = r * cos(2*theta) (m = 2.0)
            let a4 = adj_t1_vec[2];
            let d_re = ur * ur - ui * ui;
            let d_im = 2.0 * ur * ui;
            adj_ti += a4 * (d_re * ur + 2.0 * d_im * ui);
            adj_tq += a4 * (d_re * ui - 2.0 * d_im * ur);

            // beta_oc2 * r * soft_sq(sub1_sin)
            if params.beta_oc2 != 0.0 {
                let ab = a6 * params.beta_oc2;
                let u_raw = 2.0 * rec.sub1_sin;
                let u_sq = u_raw.clamp(-1.0, 1.0);
                let s_unit = u_sq * (1.5 - 0.5 * u_sq * u_sq);
                let ds_ds1 = if u_raw.abs() < 1.0 {
                    3.0 * (1.0 - u_sq * u_sq)
                } else {
                    0.0
                };
                adj_ti += ab * (s_unit * ur - 0.5 * ds_ds1 * rec.sub1_cos * ui);
                adj_tq += ab * (s_unit * ui + 0.5 * ds_ds1 * rec.sub1_cos * ur);
            }
        }

        let d_pole = adj_ti * (rec.prev_trk_i - rec.i_mid) + adj_tq * (rec.prev_trk_q - rec.q_mid);
        let d_fc_trk_log2 = d_pole * params.dpole_dlog2;
        let g_trk = 1.0 - params.pole_trk;
        let adj_i_mid = g_trk * adj_ti;
        let adj_q_mid = g_trk * adj_tq;
        adj_state.trk_lpf_i = params.pole_trk * adj_ti;
        adj_state.trk_lpf_q = params.pole_trk * adj_tq;
        (
            [0.5 * adj_i_mid; 2],
            [0.5 * adj_q_mid; 2],
            [d_fc_trk_log2, d_alpha_oct, d_beta_oc2],
        )
    }
}
