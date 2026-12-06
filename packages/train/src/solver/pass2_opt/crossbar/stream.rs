//! Frame-streaming `f_{s,core}` forward and reverse `Op-P` + signed `Q0.32` phasor crossbar
//! evaluators matching `dnam_vm` (`step_op_p_chunk_2x` at `2x` core rate and `step_op_p_core` at
//! `1x`) for exact open-loop and closed-loop `CausalLoop` parity.

use core::f64::consts::{PI, TAU};

#[path = "stream_boundary.rs"]
pub(crate) mod stream_boundary;

use dnam_kernels::{
    HILBERT_H1_STAGES, compute_t1_dc_blocker_coeffs_clamped, interpolate_hilbert_h1_alphas_f64,
};

use super::super::super::model::SonaModelF64;
use super::t1::T1SubHarmonicF64;
use super::{CrossbarForwardTrace, CrossbarGrads, Q32_TO_RAD, is_crossbar_feed_active};

#[derive(Clone, Copy)]
struct CrossbarStatic {
    q_count: usize,
    sr_core: f64,
    max_hz: f64,
    include_stereo_phase: bool,
    dc_pole: f64,
    dc_gain: f64,
    alpha_i: [f64; HILBERT_H1_STAGES],
    alpha_q: [f64; HILBERT_H1_STAGES],
    ph_freq: [f64; 4],
    ph_init: [f64; 4],
    cos_st: [f64; 4],
    sin_st: [f64; 4],
    op_p_gain: f64,
}

impl CrossbarStatic {
    fn from_model(
        model: &SonaModelF64,
        q_count: usize,
        include_stereo_phase: bool,
        sr_core: f64,
    ) -> Self {
        let base_sr = if model.sample_rate_hz.is_finite() && model.sample_rate_hz > 0.0 {
            model.sample_rate_hz
        } else {
            48_000.0
        };
        let sr_c = if sr_core.is_finite() && sr_core > 0.0 {
            sr_core
        } else {
            base_sr
        };
        let (dc_pole_f32, dc_gain_f32) = compute_t1_dc_blocker_coeffs_clamped(sr_c);
        let (ai_f32, aq_f32) = interpolate_hilbert_h1_alphas_f64(sr_c);
        let max_hz = 0.49 * base_sr;
        let ph_freq = model.phasor_freq_hz.map(|f| {
            if f.is_finite() {
                f.clamp(-max_hz, max_hz)
            } else {
                0.0
            }
        });
        let ph_init = model.phasor_init_phase_q32.map(|p| (p as f64) * Q32_TO_RAD);
        let (cos_st, sin_st) = if include_stereo_phase {
            let mut cs = [1.0; 4];
            let mut sn = [0.0; 4];
            for l in 0..4 {
                let th = if model.phasor_stereo_phase[l].is_finite() {
                    model.phasor_stereo_phase[l].clamp(-PI, PI)
                } else {
                    0.0
                };
                (sn[l], cs[l]) = th.sin_cos();
            }
            (cs, sn)
        } else {
            ([1.0; 4], [0.0; 4])
        };
        let op_p_gain = if model.crossbar_op_gains[0].is_finite() {
            model.crossbar_op_gains[0].clamp(-4.0, 4.0)
        } else {
            0.0
        };
        Self {
            q_count: q_count.clamp(1, 10),
            sr_core: sr_c,
            max_hz,
            include_stereo_phase,
            dc_pole: f64::from(dc_pole_f32),
            dc_gain: f64::from(dc_gain_f32),
            alpha_i: ai_f32.map(f64::from),
            alpha_q: aq_f32.map(f64::from),
            ph_freq,
            ph_init,
            cos_st,
            sin_st,
            op_p_gain,
        }
    }
}

/// Stateful per-frame `Op-P` + `Q0.32` phasor crossbar evaluator at arbitrary core rate `sr_core`.
#[derive(Clone)]
pub(crate) struct CrossbarForwardStream {
    st: CrossbarStatic,
    pub active: bool,
    frame: usize,
    dc_px: [f64; 2],
    dc_py: [f64; 2],
    s0_i_l: [f64; HILBERT_H1_STAGES],
    s1_i_l: [f64; HILBERT_H1_STAGES],
    s0_q_l: [f64; HILBERT_H1_STAGES],
    s1_q_l: [f64; HILBERT_H1_STAGES],
    s0_i_r: [f64; HILBERT_H1_STAGES],
    s1_i_r: [f64; HILBERT_H1_STAGES],
    s0_q_r: [f64; HILBERT_H1_STAGES],
    s1_q_r: [f64; HILBERT_H1_STAGES],
    q_prev_l: f64,
    q_prev_r: f64,
    t1: T1SubHarmonicF64,
    iq_lr: Vec<[f64; 4]>,
    op_p_feat: Vec<[f64; 4]>,
    cb_add_l: Vec<[f64; 4]>,
    cb_add_r: Vec<[f64; 4]>,
}

impl CrossbarForwardStream {
    /// Constructs a streaming crossbar evaluator at `sr_core` for `expected_frames` core frames.
    #[must_use]
    pub(crate) fn new(
        model: &SonaModelF64,
        q_count: usize,
        include_stereo_phase: bool,
        sr_core: f64,
        expected_frames: usize,
        record_trace: bool,
    ) -> Self {
        let st = CrossbarStatic::from_model(model, q_count, include_stereo_phase, sr_core);
        let active = is_crossbar_feed_active(model, st.q_count);
        let cap_trace = if active && record_trace {
            expected_frames
        } else {
            0
        };
        let cap_cb = if active {
            st.q_count * expected_frames
        } else {
            0
        };
        Self {
            st,
            active,
            frame: 0,
            dc_px: [0.0; 2],
            dc_py: [0.0; 2],
            s0_i_l: [0.0; HILBERT_H1_STAGES],
            s1_i_l: [0.0; HILBERT_H1_STAGES],
            s0_q_l: [0.0; HILBERT_H1_STAGES],
            s1_q_l: [0.0; HILBERT_H1_STAGES],
            s0_i_r: [0.0; HILBERT_H1_STAGES],
            s1_i_r: [0.0; HILBERT_H1_STAGES],
            s0_q_r: [0.0; HILBERT_H1_STAGES],
            s1_q_r: [0.0; HILBERT_H1_STAGES],
            q_prev_l: 0.0,
            q_prev_r: 0.0,
            t1: T1SubHarmonicF64::new(),
            iq_lr: Vec::with_capacity(cap_trace),
            op_p_feat: Vec::with_capacity(cap_trace),
            cb_add_l: Vec::with_capacity(cap_cb),
            cb_add_r: Vec::with_capacity(cap_cb),
        }
    }

    /// Advances one subframe `(in_l, in_r)`, returning `([f64; 4], [f64; 4])` per active quad via
    /// `(out_l, out_r)` slices of length `>= q_count`.
    pub(crate) fn step_subframe(
        &mut self,
        model: &SonaModelF64,
        in_l: f64,
        in_r: f64,
        out_l: &mut [[f64; 4]],
        out_r: &mut [[f64; 4]],
        record_trace: bool,
    ) {
        if !self.active {
            for q in 0..self.st.q_count {
                out_l[q] = [0.0; 4];
                out_r[q] = [0.0; 4];
            }
            self.frame += 1;
            return;
        }
        let dl = super::step_dc_blocker_f64(
            self.st.dc_pole,
            self.st.dc_gain,
            &mut self.dc_px[0],
            &mut self.dc_py[0],
            in_l,
        );
        let dr = super::step_dc_blocker_f64(
            self.st.dc_pole,
            self.st.dc_gain,
            &mut self.dc_px[1],
            &mut self.dc_py[1],
            in_r,
        );
        let i_l =
            super::step_allpass_chain_f64(dl, &self.st.alpha_i, &mut self.s0_i_l, &mut self.s1_i_l);
        let q_l_next =
            super::step_allpass_chain_f64(dl, &self.st.alpha_q, &mut self.s0_q_l, &mut self.s1_q_l);
        let i_r =
            super::step_allpass_chain_f64(dr, &self.st.alpha_i, &mut self.s0_i_r, &mut self.s1_i_r);
        let q_r_next =
            super::step_allpass_chain_f64(dr, &self.st.alpha_q, &mut self.s0_q_r, &mut self.s1_q_r);
        let q_l = self.q_prev_l;
        let q_r = self.q_prev_r;
        self.q_prev_l = q_l_next;
        self.q_prev_r = q_r_next;

        let feat = self.t1.step(0.5 * (i_l + i_r), 0.5 * (q_l + q_r));
        let iq = [i_l, q_l, i_r, q_r];
        if record_trace {
            self.iq_lr.push(iq);
            self.op_p_feat.push(feat);
        }

        let mut car_l = [0.0_f64; 4];
        let mut car_r = [0.0_f64; 4];
        let mut op_vec = [0.0_f64; 4];
        for l in 0..4 {
            let phi_l = self.st.ph_init[l]
                + (self.frame as f64) * TAU * self.st.ph_freq[l] / self.st.sr_core;
            let (sin_l, cos_l) = phi_l.sin_cos();
            let cos_r = cos_l * self.st.cos_st[l] - sin_l * self.st.sin_st[l];
            let sin_r = sin_l * self.st.cos_st[l] + cos_l * self.st.sin_st[l];
            let (w0, w1, w2) = (
                model.carrier_basis_w[0][l],
                model.carrier_basis_w[1][l],
                model.carrier_basis_w[2][l],
            );
            car_l[l] = w0 * (i_l * cos_l) + w1 * (q_l * sin_l) + w2 * sin_l;
            car_r[l] = w0 * (i_r * cos_r) + w1 * (q_r * sin_r) + w2 * sin_r;
            op_vec[l] = self.st.op_p_gain * feat[l];
        }
        for q in 0..self.st.q_count {
            let mut al = [0.0_f64; 4];
            let mut ar = [0.0_f64; 4];
            for l in 0..4 {
                al[l] =
                    op_vec[l] * model.op_p_to_core[q][l] + car_l[l] * model.phasor_to_core[q][l];
                ar[l] =
                    op_vec[l] * model.op_p_to_core[q][l] + car_r[l] * model.phasor_to_core[q][l];
            }
            out_l[q] = al;
            out_r[q] = ar;
        }
        self.frame += 1;
    }

    /// Converts collected frame history into [`CrossbarForwardTrace`] with `[q * n + frame]` layout.
    #[must_use]
    pub(crate) fn finish_trace(
        self,
        cb_l_by_frame: &[[f64; 4]],
        cb_r_by_frame: &[[f64; 4]],
    ) -> CrossbarForwardTrace {
        let n = self.frame;
        self.finish_trace_for_len(n, cb_l_by_frame, cb_r_by_frame)
    }

    pub(crate) fn finish_trace_for_len(
        self,
        n: usize,
        cb_l_by_frame: &[[f64; 4]],
        cb_r_by_frame: &[[f64; 4]],
    ) -> CrossbarForwardTrace {
        let q_c = self.st.q_count;
        let (mut cb_add_l, mut cb_add_r) = if self.active && cb_l_by_frame.len() >= n * q_c {
            (vec![[0.0; 4]; q_c * n], vec![[0.0; 4]; q_c * n])
        } else {
            (self.cb_add_l, self.cb_add_r)
        };
        if self.active && cb_l_by_frame.len() >= n * q_c {
            for t in 0..n {
                for q in 0..q_c {
                    cb_add_l[q * n + t] = cb_l_by_frame[t * q_c + q];
                    cb_add_r[q * n + t] = cb_r_by_frame[t * q_c + q];
                }
            }
        }
        CrossbarForwardTrace {
            n,
            q_count: q_c,
            sample_rate_hz: self.st.sr_core,
            include_stereo_phase: self.st.include_stereo_phase,
            os2x: false,
            active: self.active,
            dc_pole: self.st.dc_pole,
            dc_gain: self.st.dc_gain,
            alpha_i: self.st.alpha_i,
            alpha_q: self.st.alpha_q,
            iq_lr: self.iq_lr,
            op_p_feat: self.op_p_feat,
            cb_add_l,
            cb_add_r,
        }
    }
}

/// Evaluates `Op-P` + signed `Q0.32` phasors directly on `(in_l, in_r)` at native rate `sr_core`.
#[must_use]
pub(crate) fn eval_crossbar_forward_at_rate(
    model: &SonaModelF64,
    in_l: &[f64],
    in_r: &[f64],
    q_count: usize,
    include_stereo_phase: bool,
    sr_core: f64,
) -> CrossbarForwardTrace {
    let n = in_l.len().min(in_r.len());
    let q_c = q_count.clamp(1, 10);
    let mut stream = CrossbarForwardStream::new(model, q_c, include_stereo_phase, sr_core, n, true);
    if !stream.active || n == 0 {
        return CrossbarForwardTrace {
            n,
            q_count: q_c,
            sample_rate_hz: stream.st.sr_core,
            include_stereo_phase,
            os2x: false,
            active: false,
            dc_pole: stream.st.dc_pole,
            dc_gain: stream.st.dc_gain,
            alpha_i: stream.st.alpha_i,
            alpha_q: stream.st.alpha_q,
            iq_lr: Vec::new(),
            op_p_feat: Vec::new(),
            cb_add_l: vec![[0.0; 4]; q_c * n],
            cb_add_r: vec![[0.0; 4]; q_c * n],
        };
    }
    let mut by_frame_l = vec![[0.0_f64; 4]; n * q_c];
    let mut by_frame_r = vec![[0.0_f64; 4]; n * q_c];
    let mut row_l = [[0.0_f64; 4]; 10];
    let mut row_r = [[0.0_f64; 4]; 10];
    for t in 0..n {
        stream.step_subframe(
            model,
            in_l[t],
            in_r[t],
            &mut row_l[..q_c],
            &mut row_r[..q_c],
            true,
        );
        by_frame_l[t * q_c..(t + 1) * q_c].copy_from_slice(&row_l[..q_c]);
        by_frame_r[t * q_c..(t + 1) * q_c].copy_from_slice(&row_r[..q_c]);
    }
    stream.finish_trace(&by_frame_l, &by_frame_r)
}

#[inline]
fn step_reverse_allpass_stages(
    alpha: &[f64; HILBERT_H1_STAGES],
    s0: &mut [f64; HILBERT_H1_STAGES],
    s1: &mut [f64; HILBERT_H1_STAGES],
    d_out: f64,
) -> f64 {
    let mut g = d_out;
    for st in (0..HILBERT_H1_STAGES).rev() {
        let a = alpha[st];
        let adj_y = g + a * s0[st];
        let adj_v = a * adj_y - s0[st];
        g = adj_v;
        s0[st] = s1[st];
        s1[st] = adj_y;
    }
    g
}

#[inline]
fn step_reverse_dc_blocker(
    pole: f64,
    gain: f64,
    adj_y_next: &mut f64,
    adj_x_delay: &mut f64,
    d_out: f64,
) -> f64 {
    let adj_y = d_out + pole * *adj_y_next;
    let g_in = gain * adj_y - *adj_x_delay;
    *adj_x_delay = gain * adj_y;
    *adj_y_next = adj_y;
    g_in
}

/// Stateful reverse-time `Op-P` + `Q0.32` phasor crossbar adjoint stepping backwards over core frames.
pub(crate) struct CrossbarReverseStream {
    st: CrossbarStatic,
    active: bool,
    grads: CrossbarGrads,
    adj_y_next: [f64; 2],
    adj_x_delay: [f64; 2],
    s0_i_l: [f64; HILBERT_H1_STAGES],
    s1_i_l: [f64; HILBERT_H1_STAGES],
    s0_q_l: [f64; HILBERT_H1_STAGES],
    s1_q_l: [f64; HILBERT_H1_STAGES],
    s0_i_r: [f64; HILBERT_H1_STAGES],
    s1_i_r: [f64; HILBERT_H1_STAGES],
    s0_q_r: [f64; HILBERT_H1_STAGES],
    s1_q_r: [f64; HILBERT_H1_STAGES],
    adj_q_delay: [f64; 2],
}

impl CrossbarReverseStream {
    /// Initializes reverse state aligned with `trace`.
    #[must_use]
    pub(crate) fn new(model: &SonaModelF64, trace: &CrossbarForwardTrace) -> Self {
        Self {
            st: CrossbarStatic::from_model(
                model,
                trace.q_count,
                trace.include_stereo_phase,
                trace.sample_rate_hz,
            ),
            active: trace.active,
            grads: CrossbarGrads::default(),
            adj_y_next: [0.0; 2],
            adj_x_delay: [0.0; 2],
            s0_i_l: [0.0; HILBERT_H1_STAGES],
            s1_i_l: [0.0; HILBERT_H1_STAGES],
            s0_q_l: [0.0; HILBERT_H1_STAGES],
            s1_q_l: [0.0; HILBERT_H1_STAGES],
            s0_i_r: [0.0; HILBERT_H1_STAGES],
            s1_i_r: [0.0; HILBERT_H1_STAGES],
            s0_q_r: [0.0; HILBERT_H1_STAGES],
            s1_q_r: [0.0; HILBERT_H1_STAGES],
            adj_q_delay: [0.0; 2],
        }
    }

    /// Backprops one core subframe `t` from `(d_cb_l, d_cb_r)` (`[q * n + t]`) to `(d_in_l, d_in_r)`.
    #[allow(dead_code)]
    pub(crate) fn step_reverse_subframe(
        &mut self,
        model: &SonaModelF64,
        trace: &CrossbarForwardTrace,
        t: usize,
        d_cb_add_l: &[[f64; 4]],
        d_cb_add_r: &[[f64; 4]],
    ) -> (f64, f64) {
        self.step_reverse_subframe_at_global(model, trace, t, t, d_cb_add_l, d_cb_add_r)
    }

    /// Backprops local subframe `local_t` using global phasor frame index `global_t`.
    pub(crate) fn step_reverse_subframe_at_global(
        &mut self,
        model: &SonaModelF64,
        trace: &CrossbarForwardTrace,
        local_t: usize,
        global_t: usize,
        d_cb_add_l: &[[f64; 4]],
        d_cb_add_r: &[[f64; 4]],
    ) -> (f64, f64) {
        if !self.active || local_t >= trace.n {
            return (0.0, 0.0);
        }
        let [i_l, q_l, i_r, q_r] = trace.iq_lr[local_t];
        let feat = trace.op_p_feat[local_t];
        let (mut d_il, mut d_ql, mut d_ir, mut d_qr) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        let mut d_feat = [0.0_f64; 4];

        for l in 0..4 {
            let phi_l =
                self.st.ph_init[l] + (global_t as f64) * TAU * self.st.ph_freq[l] / self.st.sr_core;
            let (sin_l, cos_l) = phi_l.sin_cos();
            let cos_r = cos_l * self.st.cos_st[l] - sin_l * self.st.sin_st[l];
            let sin_r = sin_l * self.st.cos_st[l] + cos_l * self.st.sin_st[l];
            let (w0, w1, w2) = (
                model.carrier_basis_w[0][l],
                model.carrier_basis_w[1][l],
                model.carrier_basis_w[2][l],
            );
            let car_l = w0 * (i_l * cos_l) + w1 * (q_l * sin_l) + w2 * sin_l;
            let car_r = w0 * (i_r * cos_r) + w1 * (q_r * sin_r) + w2 * sin_r;
            let op_vec = self.st.op_p_gain * feat[l];

            let (mut d_op_vec, mut d_car_l, mut d_car_r) = (0.0_f64, 0.0_f64, 0.0_f64);
            for q in 0..self.st.q_count {
                let idx = q * trace.n + local_t;
                let gl = d_cb_add_l[idx][l];
                let gr = d_cb_add_r[idx][l];
                let glr = gl + gr;
                self.grads.d_op_p_to_core[q][l] += glr * op_vec;
                self.grads.d_phasor_to_core[q][l] += gl * car_l + gr * car_r;
                let ph_w = model.phasor_to_core[q][l];
                d_op_vec += glr * model.op_p_to_core[q][l];
                d_car_l += gl * ph_w;
                d_car_r += gr * ph_w;
            }
            if model.crossbar_op_gains[0].is_finite() && model.crossbar_op_gains[0].abs() < 4.0 {
                self.grads.d_crossbar_op_gains[0] += d_op_vec * feat[l];
            }
            self.grads.d_carrier_basis_w[0][l] += d_car_l * (i_l * cos_l) + d_car_r * (i_r * cos_r);
            self.grads.d_carrier_basis_w[1][l] += d_car_l * (q_l * sin_l) + d_car_r * (q_r * sin_r);
            self.grads.d_carrier_basis_w[2][l] += d_car_l * sin_l + d_car_r * sin_r;

            let d_phi_l = d_car_l * (-w0 * i_l * sin_l + (w1 * q_l + w2) * cos_l);
            let d_phi_r = d_car_r * (-w0 * i_r * sin_r + (w1 * q_r + w2) * cos_r);
            if model.phasor_freq_hz[l].is_finite() && model.phasor_freq_hz[l].abs() < self.st.max_hz
            {
                self.grads.d_phasor_freq_hz[l] +=
                    (d_phi_l + d_phi_r) * ((global_t as f64) * TAU / self.st.sr_core);
            }
            if self.st.include_stereo_phase
                && model.phasor_stereo_phase[l].is_finite()
                && model.phasor_stereo_phase[l].abs() < PI
            {
                self.grads.d_phasor_stereo_phase[l] += d_phi_r;
            }
            d_feat[l] = d_op_vec * self.st.op_p_gain;
            d_il += d_car_l * w0 * cos_l;
            d_ql += d_car_l * w1 * sin_l;
            d_ir += d_car_r * w0 * cos_r;
            d_qr += d_car_r * w1 * sin_r;
        }

        let i_in = 0.5 * (i_l + i_r);
        let q_in = 0.5 * (q_l + q_r);
        let r2 = i_in * i_in + q_in * q_in;
        if r2.is_finite() && r2 >= 1.0e-12 {
            let r = r2.sqrt();
            let inv_r = 1.0 / r;
            let u_re = (i_in * inv_r).clamp(-1.0, 1.0);
            let u_im = (q_in * inv_r).clamp(-1.0, 1.0);
            let (s1c, s1s, s2c, s2s) = (
                feat[0] * inv_r,
                feat[1] * inv_r,
                feat[2] * inv_r,
                feat[3] * inv_r,
            );
            let d_r = d_feat[0] * s1c + d_feat[1] * s1s + d_feat[2] * s2c + d_feat[3] * s2s;
            let d_th = 0.5 * (-d_feat[0] * s1s + d_feat[1] * s1c)
                + 0.25 * (-d_feat[2] * s2s + d_feat[3] * s2c);
            let hdi = 0.5 * (u_re * d_r - u_im * d_th);
            let hdq = 0.5 * (u_im * d_r + u_re * d_th);
            d_il += hdi;
            d_ql += hdq;
            d_ir += hdi;
            d_qr += hdq;
        }

        let d_dc_il =
            step_reverse_allpass_stages(&self.st.alpha_i, &mut self.s0_i_l, &mut self.s1_i_l, d_il);
        let d_q_next_l = self.adj_q_delay[0];
        self.adj_q_delay[0] = d_ql;
        let d_dc_ql = step_reverse_allpass_stages(
            &self.st.alpha_q,
            &mut self.s0_q_l,
            &mut self.s1_q_l,
            d_q_next_l,
        );
        let d_dc_ir =
            step_reverse_allpass_stages(&self.st.alpha_i, &mut self.s0_i_r, &mut self.s1_i_r, d_ir);
        let d_q_next_r = self.adj_q_delay[1];
        self.adj_q_delay[1] = d_qr;
        let d_dc_qr = step_reverse_allpass_stages(
            &self.st.alpha_q,
            &mut self.s0_q_r,
            &mut self.s1_q_r,
            d_q_next_r,
        );
        let g_in_l = step_reverse_dc_blocker(
            self.st.dc_pole,
            self.st.dc_gain,
            &mut self.adj_y_next[0],
            &mut self.adj_x_delay[0],
            d_dc_il + d_dc_ql,
        );
        let g_in_r = step_reverse_dc_blocker(
            self.st.dc_pole,
            self.st.dc_gain,
            &mut self.adj_y_next[1],
            &mut self.adj_x_delay[1],
            d_dc_ir + d_dc_qr,
        );
        (g_in_l, g_in_r)
    }

    /// Consumes the stream, returning accumulated [`CrossbarGrads`].
    #[must_use]
    pub(crate) fn into_grads(self) -> CrossbarGrads {
        self.grads
    }
}
