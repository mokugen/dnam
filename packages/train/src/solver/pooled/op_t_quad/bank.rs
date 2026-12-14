//! Multi-quad `Op-T` bank evaluation and reverse-time BPTT (`1..=4` `TransportQuad`s),
//! implementing causal Step 10 `Pass A` (`m_tap`, quadrature AM, wet DC) and `Pass B`
//! (`m_series` lower-triangular cascade + `alpha_sum_fb` sum-bus coupling) matching `dnam-vm`.

use super::super::super::model::TransportQuadF64;
use super::adjoint::OpTQuadReverseState;
use super::forward::{
    OpTForwardWorkspace, OpTOutTarget, OpTQuadStepState, OpTResolvedParams, OpTTopRead,
    eval_op_t_quad_forward_into,
};
use super::grads::{OpTCbLfoContext, OpTQuadAdjointGrads, OpTQuadAdjointSlices, m_series_slot};
use super::{has_wet_op_t_output, is_op_t_quad_active};

pub(crate) const INV_ACTIVE_QUADS_F64: [f64; 5] = [0.0, 1.0, 0.5, 1.0 / 3.0, 0.25];

/// Configuration for evaluating the `1..=4` `TransportQuad` bank with `ControlBus` Quad-LFOs.
#[derive(Clone, Copy, Debug)]
pub struct OpTBankEvalSpec<'a> {
    /// Active number of transport quads (`1..=4`).
    pub active_quads: usize,
    /// Host sample rate in Hz.
    pub sample_rate_hz: f64,
    /// Wet output DC blocker pole at `48 kHz`.
    pub wet_dc_pole_48k: f64,
    /// Optional `ControlBus` Quad-LFO frequencies and skews for bound lanes.
    pub cb_lfo: &'a OpTCbLfoContext,
}

/// Advances one synchronized frame across `0..active_q` active `Op-T` quads (`Pass A` wet outputs
/// and bank sum/mean, followed by `Pass B` causal `m_series` + `alpha_sum_fb` feedback writeback).
///
/// Returns `([wet_sum_l, wet_sum_r], y_wet_per_q, mean_lr)`.
pub(crate) fn step_op_t_bank_frame_fwd(
    fwd: &mut [Option<OpTQuadStepState>; 4],
    tops: &[Option<OpTTopRead>; 4],
    active_q: usize,
    x_l: f64,
    x_r: f64,
) -> ([f64; 2], [[f64; 2]; 4], [f64; 2]) {
    let aq = active_q.min(4);
    let mut y_wet = [[0.0_f64; 2]; 4];
    let (mut sum_l, mut sum_r) = (0.0_f64, 0.0_f64);
    for q in 0..aq {
        if let (Some(st), Some(top)) = (fwd[q].as_mut(), tops[q].as_ref()) {
            let (ql, qr) = st.step_wet_output(top);
            y_wet[q] = [ql, qr];
            sum_l += ql;
            sum_r += qr;
        }
    }
    let inv_q = INV_ACTIVE_QUADS_F64[aq];
    let mean_l = sum_l * inv_q;
    let mean_r = sum_r * inv_q;

    for q in 0..aq {
        let Some(st) = fwd[q].as_mut() else {
            continue;
        };
        let Some(top) = tops[q].as_ref() else {
            continue;
        };
        let (mut ser_l, mut ser_r) = (0.0_f64, 0.0_f64);
        for (src, y_src) in y_wet.iter().enumerate().take(q) {
            if let Some(slot) = m_series_slot(q, src) {
                let w = st.p.m_series[slot];
                ser_l += w * y_src[0];
                ser_r += w * y_src[1];
            }
        }
        let s_sum_l = st.p.alpha_sum_fb * mean_l;
        let s_sum_r = st.p.alpha_sum_fb * mean_r;
        st.step_end_of_frame_feedback(top, x_l + ser_l, x_r + ser_r, s_sum_l, s_sum_r);
    }

    ([sum_l, sum_r], y_wet, [mean_l, mean_r])
}

/// Inputs for reverse-time bank step [`step_op_t_bank_frame_rev`] at frame `t`.
pub(crate) struct OpTBankFrameRevIn<'a> {
    pub fwd: &'a [Option<OpTQuadStepState>; 4],
    pub active_q: usize,
    pub t: usize,
    pub x_l: f64,
    pub x_r: f64,
    pub y_wet_t: [[f64; 2]; 4],
    pub mean_t: [f64; 2],
    pub d_out_l: f64,
    pub d_out_r: f64,
}

/// Reverses one synchronized bank frame (`Pass B` feedback pullback -> `m_series` & `alpha_sum_fb`
/// coupling -> `Pass A` wet output pullback). Returns `(d_x_lr, d_vr_end_per_q, d_rwin_freeze_per_q)`.
pub(crate) fn step_op_t_bank_frame_rev(
    rev: &mut [Option<OpTQuadReverseState>; 4],
    inp: &OpTBankFrameRevIn<'_>,
) -> ([f64; 2], [[f64; 4]; 4], [[f64; 4]; 4]) {
    let aq = inp.active_q.min(4);
    let mut d_vr_end = [[0.0_f64; 4]; 4];
    let mut d_rwin_freeze = [[0.0_f64; 4]; 4];
    let mut d_x_l_total = 0.0_f64;
    let mut d_x_r_total = 0.0_f64;
    let mut d_mean_l = 0.0_f64;
    let mut d_mean_r = 0.0_f64;
    let mut d_y_wet = [[0.0_f64; 2]; 4];

    for q in (0..aq).rev() {
        let (Some(fw), Some(rv)) = (inp.fwd[q].as_ref(), rev[q].as_mut()) else {
            continue;
        };
        let (mut ser_l, mut ser_r) = (0.0_f64, 0.0_f64);
        for (src, y_src) in inp.y_wet_t.iter().enumerate().take(q) {
            if let Some(slot) = m_series_slot(q, src) {
                let w = fw.p.m_series[slot];
                ser_l += w * y_src[0];
                ser_r += w * y_src[1];
            }
        }
        let (d_vr_fb, d_rwf, d_xq_l, d_xq_r, d_ssum_l, d_ssum_r) =
            rv.reverse_end_of_frame_feedback(fw, inp.t, inp.x_l + ser_l, inp.x_r + ser_r);
        d_vr_end[q] = d_vr_fb;
        d_rwin_freeze[q] = d_rwf;
        d_x_l_total += d_xq_l;
        d_x_r_total += d_xq_r;

        if fw.p.alpha_sum_fb_open {
            rv.grads.d_alpha_sum_fb += d_ssum_l * inp.mean_t[0] + d_ssum_r * inp.mean_t[1];
        }
        d_mean_l += fw.p.alpha_sum_fb * d_ssum_l;
        d_mean_r += fw.p.alpha_sum_fb * d_ssum_r;

        for (src, dy_src) in d_y_wet.iter_mut().enumerate().take(q) {
            if let Some(slot) = m_series_slot(q, src) {
                if fw.p.m_series_open[slot] {
                    rv.grads.d_m_series[slot] +=
                        d_xq_l * inp.y_wet_t[src][0] + d_xq_r * inp.y_wet_t[src][1];
                }
                let w = fw.p.m_series[slot];
                dy_src[0] += w * d_xq_l;
                dy_src[1] += w * d_xq_r;
            }
        }
    }

    let inv_q = INV_ACTIVE_QUADS_F64[aq];
    let d_mean_contrib_l = inv_q * d_mean_l;
    let d_mean_contrib_r = inv_q * d_mean_r;

    for q in 0..aq {
        let (Some(fw), Some(rv)) = (inp.fwd[q].as_ref(), rev[q].as_mut()) else {
            continue;
        };
        let d_yl = inp.d_out_l + d_mean_contrib_l + d_y_wet[q][0];
        let d_yr = inp.d_out_r + d_mean_contrib_r + d_y_wet[q][1];
        let d_vr_wet = rv.reverse_wet_output(fw, inp.t, d_yl, d_yr);
        for k in 0..4 {
            d_vr_end[q][k] += d_vr_wet[k];
        }
    }

    ([d_x_l_total, d_x_r_total], d_vr_end, d_rwin_freeze)
}

/// Forward output of [`step_op_t_bank_highway_frame_fwd`] for one `1x` host frame.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct OpTBankHighwayFwdOut {
    pub wet_sum: [f64; 2],
    pub y_wet: [[f64; 2]; 4],
    pub mean_per_q: [[f64; 2]; 4],
}

/// Advances one synchronized Strip-Highway frame across `0..active_q` `TransportQuad`s, matching
/// `dnam_vm`'s `step_post_strip_temporal_bus_1x`:
/// - `Pass A`: evaluates `y_wet[q]` and cumulative prefix sums `prefix_sum[q] = sum_{j <= q} y_wet[j]`.
/// - `Pass B`: feeds each quad `q` with `feed_q + quad_uin_send * u_front + ser_q`, where
///   `feed_q = causal_prefixes[q]` when `(quad_vt_causal_mask & (1 << q)) != 0 && q + 1 < active_q`
///   else `y_strips`, and `mean_q = prefix_sum[q] / (q + 1)` when `(quad_vt_causal_mask & (1 << q)) != 0`
///   else `sum_all / active_q` (`ADR-0030`, `ref[dsp.crossbar.top-of-frame]`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_op_t_bank_highway_frame_fwd(
    fwd: &mut [Option<OpTQuadStepState>; 4],
    tops: &[Option<OpTTopRead>; 4],
    active_q: usize,
    quad_vt_causal_mask: u8,
    y_strips: [f64; 2],
    causal_prefixes: &[[f64; 2]; 3],
    u_front: [f64; 2],
    quad_uin_send: f64,
) -> OpTBankHighwayFwdOut {
    let aq = active_q.min(4);
    let mut y_wet = [[0.0_f64; 2]; 4];
    let mut prefix_sum = [[0.0_f64; 2]; 4];
    let (mut sum_l, mut sum_r) = (0.0_f64, 0.0_f64);
    for q in 0..aq {
        if let (Some(st), Some(top)) = (fwd[q].as_mut(), tops[q].as_ref()) {
            let (ql, qr) = st.step_wet_output(top);
            y_wet[q] = [ql, qr];
            sum_l += ql;
            sum_r += qr;
        }
        prefix_sum[q] = [sum_l, sum_r];
    }
    let inv_all = INV_ACTIVE_QUADS_F64[aq];
    let mean_all = [sum_l * inv_all, sum_r * inv_all];
    let u_send = [quad_uin_send * u_front[0], quad_uin_send * u_front[1]];
    let mut mean_per_q = [[0.0_f64; 2]; 4];

    for q in 0..aq {
        let is_vt_causal = (quad_vt_causal_mask & (1_u8 << q)) != 0;
        let mean_q = if is_vt_causal {
            let inv_p = INV_ACTIVE_QUADS_F64[q + 1];
            [prefix_sum[q][0] * inv_p, prefix_sum[q][1] * inv_p]
        } else {
            mean_all
        };
        mean_per_q[q] = mean_q;
        let (Some(st), Some(top)) = (fwd[q].as_mut(), tops[q].as_ref()) else {
            continue;
        };
        let feed_q = if is_vt_causal && q + 1 < aq {
            causal_prefixes[q]
        } else {
            y_strips
        };
        let (mut ser_l, mut ser_r) = (0.0_f64, 0.0_f64);
        for (src, y_src) in y_wet.iter().enumerate().take(q) {
            if let Some(slot) = m_series_slot(q, src) {
                let w = st.p.m_series[slot];
                ser_l += w * y_src[0];
                ser_r += w * y_src[1];
            }
        }
        let xq_l = feed_q[0] + u_send[0] + ser_l;
        let xq_r = feed_q[1] + u_send[1] + ser_r;
        let s_sum_l = st.p.alpha_sum_fb * mean_q[0];
        let s_sum_r = st.p.alpha_sum_fb * mean_q[1];
        st.step_end_of_frame_feedback(top, xq_l, xq_r, s_sum_l, s_sum_r);
    }

    OpTBankHighwayFwdOut {
        wet_sum: [sum_l, sum_r],
        y_wet,
        mean_per_q,
    }
}

/// Inputs for [`step_op_t_bank_highway_frame_rev`] at frame `t`.
pub(crate) struct OpTBankHighwayRevIn<'a> {
    pub fwd: &'a [Option<OpTQuadStepState>; 4],
    pub active_q: usize,
    pub quad_vt_causal_mask: u8,
    pub t: usize,
    pub y_strips: [f64; 2],
    pub causal_prefixes: [[f64; 2]; 3],
    pub u_front: [f64; 2],
    pub quad_uin_send: f64,
    pub quad_uin_send_open: bool,
    pub y_wet_t: [[f64; 2]; 4],
    pub mean_per_q_t: [[f64; 2]; 4],
    pub d_out_l: f64,
    pub d_out_r: f64,
}

/// Reverse outputs of [`step_op_t_bank_highway_frame_rev`] at frame `t`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct OpTBankHighwayRevOut {
    pub d_y_strips: [f64; 2],
    pub d_causal_prefixes: [[f64; 2]; 3],
    pub d_u_front: [f64; 2],
    pub d_quad_uin_send: f64,
    pub d_vr_end: [[f64; 4]; 4],
    pub d_rwin_freeze: [[f64; 4]; 4],
}

/// Exact reverse-mode pullback of [`step_op_t_bank_highway_frame_fwd`].
pub(crate) fn step_op_t_bank_highway_frame_rev(
    rev: &mut [Option<OpTQuadReverseState>; 4],
    inp: &OpTBankHighwayRevIn<'_>,
) -> OpTBankHighwayRevOut {
    let aq = inp.active_q.min(4);
    let mut out = OpTBankHighwayRevOut::default();
    let mut d_mean_all_l = 0.0_f64;
    let mut d_mean_all_r = 0.0_f64;
    let mut d_y_wet = [[0.0_f64; 2]; 4];
    let u_send = [
        inp.quad_uin_send * inp.u_front[0],
        inp.quad_uin_send * inp.u_front[1],
    ];

    for q in (0..aq).rev() {
        let (Some(fw), Some(rv)) = (inp.fwd[q].as_ref(), rev[q].as_mut()) else {
            continue;
        };
        let is_vt_causal = (inp.quad_vt_causal_mask & (1_u8 << q)) != 0;
        let feed_q = if is_vt_causal && q + 1 < aq {
            inp.causal_prefixes[q]
        } else {
            inp.y_strips
        };
        let (mut ser_l, mut ser_r) = (0.0_f64, 0.0_f64);
        for (src, y_src) in inp.y_wet_t.iter().enumerate().take(q) {
            if let Some(slot) = m_series_slot(q, src) {
                let w = fw.p.m_series[slot];
                ser_l += w * y_src[0];
                ser_r += w * y_src[1];
            }
        }
        let (d_vr_fb, d_rwf, d_xq_l, d_xq_r, d_ssum_l, d_ssum_r) = rv
            .reverse_end_of_frame_feedback(
                fw,
                inp.t,
                feed_q[0] + u_send[0] + ser_l,
                feed_q[1] + u_send[1] + ser_r,
            );
        out.d_vr_end[q] = d_vr_fb;
        out.d_rwin_freeze[q] = d_rwf;

        if is_vt_causal && q + 1 < aq {
            out.d_causal_prefixes[q][0] += d_xq_l;
            out.d_causal_prefixes[q][1] += d_xq_r;
        } else {
            out.d_y_strips[0] += d_xq_l;
            out.d_y_strips[1] += d_xq_r;
        }
        out.d_u_front[0] += inp.quad_uin_send * d_xq_l;
        out.d_u_front[1] += inp.quad_uin_send * d_xq_r;
        if inp.quad_uin_send_open {
            out.d_quad_uin_send += d_xq_l * inp.u_front[0] + d_xq_r * inp.u_front[1];
        }

        let mean_q = inp.mean_per_q_t[q];
        if fw.p.alpha_sum_fb_open {
            rv.grads.d_alpha_sum_fb += d_ssum_l * mean_q[0] + d_ssum_r * mean_q[1];
        }
        let dm_l = fw.p.alpha_sum_fb * d_ssum_l;
        let dm_r = fw.p.alpha_sum_fb * d_ssum_r;
        if is_vt_causal {
            let inv_p = INV_ACTIVE_QUADS_F64[q + 1];
            for dy in d_y_wet.iter_mut().take(q + 1) {
                dy[0] += inv_p * dm_l;
                dy[1] += inv_p * dm_r;
            }
        } else {
            d_mean_all_l += dm_l;
            d_mean_all_r += dm_r;
        }

        for (src, dy_src) in d_y_wet.iter_mut().enumerate().take(q) {
            if let Some(slot) = m_series_slot(q, src) {
                if fw.p.m_series_open[slot] {
                    rv.grads.d_m_series[slot] +=
                        d_xq_l * inp.y_wet_t[src][0] + d_xq_r * inp.y_wet_t[src][1];
                }
                let w = fw.p.m_series[slot];
                dy_src[0] += w * d_xq_l;
                dy_src[1] += w * d_xq_r;
            }
        }
    }

    let inv_all = INV_ACTIVE_QUADS_F64[aq];
    let d_mean_contrib_l = inv_all * d_mean_all_l;
    let d_mean_contrib_r = inv_all * d_mean_all_r;

    for q in 0..aq {
        let (Some(fw), Some(rv)) = (inp.fwd[q].as_ref(), rev[q].as_mut()) else {
            continue;
        };
        let d_yl = inp.d_out_l + d_mean_contrib_l + d_y_wet[q][0];
        let d_yr = inp.d_out_r + d_mean_contrib_r + d_y_wet[q][1];
        let d_vr_wet = rv.reverse_wet_output(fw, inp.t, d_yl, d_yr);
        for k in 0..4 {
            out.d_vr_end[q][k] += d_vr_wet[k];
        }
    }

    out
}

#[inline]
fn bank_has_inter_quad_coupling(quads: &[TransportQuadF64; 4], active_q: usize) -> bool {
    if active_q <= 1 {
        return false;
    }
    for (q, tq) in quads.iter().enumerate().take(active_q) {
        if tq.alpha_sum_fb.abs() > 1.0e-12 {
            return true;
        }
        for src in 0..q {
            if let Some(slot) = m_series_slot(q, src)
                && tq.m_series[slot].abs() > 1.0e-12
            {
                return true;
            }
        }
    }
    false
}

/// Evaluates all `1..=active_quads` `TransportQuad`s (`Op-T` End-of-Frame summation + series
/// and sum-bus coupling) with optional joint reverse BPTT into `[OpTQuadAdjointGrads; 4]`.
pub fn eval_op_t_bank_stereo_and_adjoint(
    x_l: &[f64],
    x_r: &[f64],
    quads: &[TransportQuadF64; 4],
    active_quads: usize,
    sample_rate_hz: f64,
    wet_dc_pole_48k: f64,
    adj_opt: Option<OpTQuadAdjointSlices<'_>>,
) -> (Vec<f64>, Vec<f64>, [OpTQuadAdjointGrads; 4]) {
    let cb_default = OpTCbLfoContext::default();
    eval_op_t_bank_stereo_with_cb_lfo_and_adjoint(
        (x_l, x_r),
        quads,
        OpTBankEvalSpec {
            active_quads,
            sample_rate_hz,
            wet_dc_pole_48k,
            cb_lfo: &cb_default,
        },
        adj_opt,
    )
}

/// Evaluates all `1..=active_quads` `TransportQuad`s with `ControlBus` Quad-LFO
/// bindings (`OpTCbLfoContext`) and optional joint reverse BPTT.
pub fn eval_op_t_bank_stereo_with_cb_lfo_and_adjoint(
    inputs: (&[f64], &[f64]),
    quads: &[TransportQuadF64; 4],
    spec: OpTBankEvalSpec<'_>,
    mut adj_opt: Option<OpTQuadAdjointSlices<'_>>,
) -> (Vec<f64>, Vec<f64>, [OpTQuadAdjointGrads; 4]) {
    let (x_l, x_r) = inputs;
    let n = x_l.len().min(x_r.len());
    let mut out_l = vec![0.0_f64; n];
    let mut out_r = vec![0.0_f64; n];
    let mut all_grads = [OpTQuadAdjointGrads::default(); 4];
    let active_q = spec.active_quads.min(4);
    if n == 0 || active_q == 0 {
        return (out_l, out_r, all_grads);
    }
    let coupled = bank_has_inter_quad_coupling(quads, active_q);
    if adj_opt.is_none() && !coupled {
        let mut ws = OpTForwardWorkspace::default();
        for q in 0..active_q {
            if !has_wet_op_t_output(&quads[q]) {
                continue;
            }
            let resolved = OpTResolvedParams::from_quad_with_os_and_cb(
                &quads[q],
                spec.sample_rate_hz,
                n,
                spec.wet_dc_pole_48k,
                (0, [0.0; 4], spec.cb_lfo),
            );
            eval_op_t_quad_forward_into(
                &resolved,
                (Some(&x_l[..n]), Some(&x_r[..n])),
                n,
                None,
                &mut ws,
                OpTOutTarget::Stereo {
                    out_l: &mut out_l,
                    out_r: &mut out_r,
                    add: true,
                },
            );
        }
        return (out_l, out_r, all_grads);
    }

    let record_trace = adj_opt.is_some();
    let mut fwd: [Option<OpTQuadStepState>; 4] = core::array::from_fn(|q| {
        if q < active_q && is_op_t_quad_active(&quads[q]) {
            let resolved = OpTResolvedParams::from_quad_with_os_and_cb(
                &quads[q],
                spec.sample_rate_hz,
                n,
                spec.wet_dc_pole_48k,
                (0, [0.0; 4], spec.cb_lfo),
            );
            Some(OpTQuadStepState::new(resolved, n, record_trace))
        } else {
            None
        }
    });

    let mut y_wet_hist = if record_trace {
        vec![[[0.0_f64; 2]; 4]; n]
    } else {
        Vec::new()
    };
    let mut mean_hist = if record_trace {
        vec![[0.0_f64; 2]; n]
    } else {
        Vec::new()
    };

    for t in 0..n {
        let tops: [Option<OpTTopRead>; 4] = core::array::from_fn(|q| {
            fwd[q]
                .as_ref()
                .map(OpTQuadStepState::step_top_of_frame_read)
        });
        let ([wl_sum, wr_sum], y_wet, mean_lr) =
            step_op_t_bank_frame_fwd(&mut fwd, &tops, active_q, x_l[t], x_r[t]);
        out_l[t] = wl_sum;
        out_r[t] = wr_sum;
        if record_trace {
            y_wet_hist[t] = y_wet;
            mean_hist[t] = mean_lr;
        }
    }

    if let Some(ref mut adj_s) = adj_opt {
        let mut rev: [Option<OpTQuadReverseState>; 4] =
            core::array::from_fn(|q| fwd[q].as_ref().map(|_| OpTQuadReverseState::new(n)));
        for t in (0..n).rev() {
            let ([d_xl, d_xr], d_vr_end, d_rwf) = step_op_t_bank_frame_rev(
                &mut rev,
                &OpTBankFrameRevIn {
                    fwd: &fwd,
                    active_q,
                    t,
                    x_l: x_l[t],
                    x_r: x_r[t],
                    y_wet_t: y_wet_hist[t],
                    mean_t: mean_hist[t],
                    d_out_l: adj_s.d_out_l[t],
                    d_out_r: adj_s.d_out_r[t],
                },
            );
            if let Some(ref mut gxl) = adj_s.grad_x_l {
                gxl[t] += d_xl;
            }
            if let Some(ref mut gxr) = adj_s.grad_x_r {
                gxr[t] += d_xr;
            }
            for q in 0..active_q {
                if let (Some(fw), Some(rv)) = (fwd[q].as_ref(), rev[q].as_mut()) {
                    rv.reverse_top_of_frame_read(fw, t, [d_vr_end[q], [0.0; 4]], d_rwf[q]);
                }
            }
        }
        for q in 0..active_q {
            if let (Some(fw), Some(rv)) = (fwd[q].take(), rev[q].take()) {
                all_grads[q] = rv.finalize(&fw);
            }
        }
    }

    (out_l, out_r, all_grads)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_op_t_bank_m_series_and_alpha_sum_fb_central_fd_rel_err_1e6() {
        let n = 160_usize;
        let in_l: Vec<f64> = (0..n).map(|t| 0.35 * ((t as f64) * 0.13).sin()).collect();
        let in_r: Vec<f64> = (0..n).map(|t| -0.30 * ((t as f64) * 0.19).cos()).collect();
        let d_out_l: Vec<f64> = (0..n).map(|t| ((t as f64) * 0.29).cos()).collect();
        let d_out_r: Vec<f64> = (0..n).map(|t| ((t as f64) * 0.17).sin()).collect();
        let obj = |yl: &[f64], yr: &[f64]| -> f64 {
            yl.iter().zip(&d_out_l).map(|(a, b)| a * b).sum::<f64>()
                + yr.iter().zip(&d_out_r).map(|(a, b)| a * b).sum::<f64>()
        };
        let dc_5hz = f64::from(dnam_vm::math::DC_BLOCKER_5HZ_48K_F32);
        let mut quads = [TransportQuadF64::default(); 4];
        for q in 0..4 {
            quads[q] = TransportQuadF64 {
                delay_samples: [7.0 + q as f64 * 3.0, 9.5 + q as f64 * 2.5, 13.0, 17.5],
                g_loop: if q % 2 == 0 { 0.55 } else { -0.48 },
                damp_pole: 0.25,
                input_gains: [0.45, -0.35, 0.30, -0.25],
                wet_tap_l: [0.50, 0.20, -0.30, 0.15],
                wet_tap_r: [0.15, -0.45, 0.25, 0.35],
                m_tap: [0.85, 0.70, 0.90, 0.60],
                m_series: [0.40, -0.32, 0.28, 0.22, -0.36, 0.34],
                m_fb_alpha: 0.62,
                m_fb_beta: -0.95,
                am_depth: -0.35,
                eta_even: -0.20,
                alpha_sum_fb: if q % 2 == 0 { -0.22 } else { 0.18 },
                freeze_mix: 0.25,
                freeze_ortho_mix: 0.60,
                lfo_rate_hz: 3.1,
                ..Default::default()
            };
        }
        let mut gx_l = vec![0.0_f64; n];
        let mut gx_r = vec![0.0_f64; n];
        let (_, _, grads) = eval_op_t_bank_stereo_and_adjoint(
            &in_l,
            &in_r,
            &quads,
            4,
            48_000.0,
            dc_5hz,
            Some(OpTQuadAdjointSlices {
                d_out_l: &d_out_l,
                d_out_r: &d_out_r,
                grad_x_l: Some(&mut gx_l),
                grad_x_r: Some(&mut gx_r),
            }),
        );
        let eps = 1.0e-5_f64;
        let check = |name: &str, ana: f64, edit: &dyn Fn(&mut [TransportQuadF64; 4], f64)| {
            let (mut qp, mut qm) = (quads, quads);
            edit(&mut qp, eps);
            edit(&mut qm, -eps);
            let (pl, pr, _) =
                eval_op_t_bank_stereo_and_adjoint(&in_l, &in_r, &qp, 4, 48_000.0, dc_5hz, None);
            let (ml, mr, _) =
                eval_op_t_bank_stereo_and_adjoint(&in_l, &in_r, &qm, 4, 48_000.0, dc_5hz, None);
            let fd = (obj(&pl, &pr) - obj(&ml, &mr)) / (2.0 * eps);
            let rel = (ana - fd).abs() / ana.abs().max(fd.abs()).max(1.0e-9);
            assert!(
                rel < 1.0e-6,
                "{name} central FD mismatch: ana={ana} fd={fd} rel_err={rel}"
            );
        };
        check("q1 m_series[0]", grads[1].d_m_series[0], &|qs, d| {
            qs[1].m_series[0] += d
        });
        check("q2 m_series[1]", grads[2].d_m_series[1], &|qs, d| {
            qs[2].m_series[1] += d
        });
        check("q2 m_series[2]", grads[2].d_m_series[2], &|qs, d| {
            qs[2].m_series[2] += d
        });
        check("q3 m_series[3]", grads[3].d_m_series[3], &|qs, d| {
            qs[3].m_series[3] += d
        });
        check("q3 m_series[4]", grads[3].d_m_series[4], &|qs, d| {
            qs[3].m_series[4] += d
        });
        check("q3 m_series[5]", grads[3].d_m_series[5], &|qs, d| {
            qs[3].m_series[5] += d
        });
        for q in 0..4 {
            check(
                &format!("q{q} alpha_sum_fb"),
                grads[q].d_alpha_sum_fb,
                &|qs, d| qs[q].alpha_sum_fb += d,
            );
        }
        let (mut xlp, mut xlm) = (in_l.clone(), in_l.clone());
        xlp[17] += eps;
        xlm[17] -= eps;
        let (pl, pr, _) =
            eval_op_t_bank_stereo_and_adjoint(&xlp, &in_r, &quads, 4, 48_000.0, dc_5hz, None);
        let (ml, mr, _) =
            eval_op_t_bank_stereo_and_adjoint(&xlm, &in_r, &quads, 4, 48_000.0, dc_5hz, None);
        let fd_x = (obj(&pl, &pr) - obj(&ml, &mr)) / (2.0 * eps);
        let rel_x = (gx_l[17] - fd_x).abs() / gx_l[17].abs().max(fd_x.abs()).max(1.0e-9);
        assert!(rel_x < 1.0e-6, "bank x_l[17] rel_err={rel_x}");
    }
}
