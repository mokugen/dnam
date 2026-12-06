//! Streaming `O(1)` boundary state snapshots (`CrossbarStreamBoundary`, `CrossbarReverseCarry`)
//! and global-phase chunk helpers for [`super::CrossbarForwardStream`] and
//! [`super::CrossbarReverseStream`] (`SPEC.md` §3.2).

use dnam_kernels::HILBERT_H1_STAGES;

use super::super::super::super::model::SonaModelF64;
use super::super::t1::T1SubHarmonicF64;
use super::super::{CrossbarForwardTrace, CrossbarGrads};
use super::{CrossbarForwardStream, CrossbarReverseStream};

/// Exact `O(1)` forward state carried across streaming chunk seams by [`CrossbarForwardStream`].
#[derive(Clone, Debug)]
pub(crate) struct CrossbarStreamBoundary {
    pub frame: usize,
    pub dc_px: [f64; 2],
    pub dc_py: [f64; 2],
    pub s0_i_l: [f64; HILBERT_H1_STAGES],
    pub s1_i_l: [f64; HILBERT_H1_STAGES],
    pub s0_q_l: [f64; HILBERT_H1_STAGES],
    pub s1_q_l: [f64; HILBERT_H1_STAGES],
    pub s0_i_r: [f64; HILBERT_H1_STAGES],
    pub s1_i_r: [f64; HILBERT_H1_STAGES],
    pub s0_q_r: [f64; HILBERT_H1_STAGES],
    pub s1_q_r: [f64; HILBERT_H1_STAGES],
    pub q_prev_l: f64,
    pub q_prev_r: f64,
    t1: T1SubHarmonicF64,
}

/// Exact `O(1)` reverse adjoint carry passed backwards from chunk `c+1` to chunk `c`.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct CrossbarReverseCarry {
    pub adj_y_next: [f64; 2],
    pub adj_x_delay: [f64; 2],
    pub s0_i_l: [f64; HILBERT_H1_STAGES],
    pub s1_i_l: [f64; HILBERT_H1_STAGES],
    pub s0_q_l: [f64; HILBERT_H1_STAGES],
    pub s1_q_l: [f64; HILBERT_H1_STAGES],
    pub s0_i_r: [f64; HILBERT_H1_STAGES],
    pub s1_i_r: [f64; HILBERT_H1_STAGES],
    pub s0_q_r: [f64; HILBERT_H1_STAGES],
    pub s1_q_r: [f64; HILBERT_H1_STAGES],
    pub adj_q_delay: [f64; 2],
}

impl Default for CrossbarReverseCarry {
    fn default() -> Self {
        Self {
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
}

impl CrossbarForwardStream {
    /// Captures exact `O(1)` filter, Hilbert, and frame-index boundary state at a chunk seam.
    #[must_use]
    pub(crate) fn snapshot_boundary(&self) -> CrossbarStreamBoundary {
        CrossbarStreamBoundary {
            frame: self.frame,
            dc_px: self.dc_px,
            dc_py: self.dc_py,
            s0_i_l: self.s0_i_l,
            s1_i_l: self.s1_i_l,
            s0_q_l: self.s0_q_l,
            s1_q_l: self.s1_q_l,
            s0_i_r: self.s0_i_r,
            s1_i_r: self.s1_i_r,
            s0_q_r: self.s0_q_r,
            s1_q_r: self.s1_q_r,
            q_prev_l: self.q_prev_l,
            q_prev_r: self.q_prev_r,
            t1: self.t1.clone(),
        }
    }

    /// Restores exact `O(1)` boundary state to resume forward evaluation at chunk `c`.
    pub(crate) fn restore_boundary(&mut self, b: &CrossbarStreamBoundary) {
        self.frame = b.frame;
        self.dc_px = b.dc_px;
        self.dc_py = b.dc_py;
        self.s0_i_l = b.s0_i_l;
        self.s1_i_l = b.s1_i_l;
        self.s0_q_l = b.s0_q_l;
        self.s1_q_l = b.s1_q_l;
        self.s0_i_r = b.s0_i_r;
        self.s1_i_r = b.s1_i_r;
        self.s0_q_r = b.s0_q_r;
        self.s1_q_r = b.s1_q_r;
        self.q_prev_l = b.q_prev_l;
        self.q_prev_r = b.q_prev_r;
        self.t1 = b.t1.clone();
    }
}

impl CrossbarReverseStream {
    /// Restores reverse adjoint carry at the end of chunk `c` (from chunk `c+1`'s entry).
    #[allow(dead_code)]
    pub(crate) fn restore_reverse_carry(&mut self, c: &CrossbarReverseCarry) {
        self.adj_y_next = c.adj_y_next;
        self.adj_x_delay = c.adj_x_delay;
        self.s0_i_l = c.s0_i_l;
        self.s1_i_l = c.s1_i_l;
        self.s0_q_l = c.s0_q_l;
        self.s1_q_l = c.s1_q_l;
        self.s0_i_r = c.s0_i_r;
        self.s1_i_r = c.s1_i_r;
        self.s0_q_r = c.s0_q_r;
        self.s1_q_r = c.s1_q_r;
        self.adj_q_delay = c.adj_q_delay;
    }

    /// Captures reverse adjoint carry at the entry of chunk `c` to pass into chunk `c-1`.
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn snapshot_reverse_carry(&self) -> CrossbarReverseCarry {
        CrossbarReverseCarry {
            adj_y_next: self.adj_y_next,
            adj_x_delay: self.adj_x_delay,
            s0_i_l: self.s0_i_l,
            s1_i_l: self.s1_i_l,
            s0_q_l: self.s0_q_l,
            s1_q_l: self.s1_q_l,
            s0_i_r: self.s0_i_r,
            s1_i_r: self.s1_i_r,
            s0_q_r: self.s0_q_r,
            s1_q_r: self.s1_q_r,
            adj_q_delay: self.adj_q_delay,
        }
    }

    /// Constructs a persistent streaming reverse accumulator decoupled from any single chunk trace.
    #[must_use]
    pub(crate) fn new_streaming(
        model: &SonaModelF64,
        q_count: usize,
        include_stereo_phase: bool,
        sr_core: f64,
        active: bool,
    ) -> Self {
        Self {
            st: super::CrossbarStatic::from_model(model, q_count, include_stereo_phase, sr_core),
            active,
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

    /// Backprops one chunk trace starting at global `frame_start`, updating `self.grads` and
    /// carrying reverse filter adjoints internally across chunks.
    pub(crate) fn step_reverse_chunk_at_global(
        &mut self,
        model: &SonaModelF64,
        trace: &CrossbarForwardTrace,
        frame_start: usize,
        d_cb_add_l: &[[f64; 4]],
        d_cb_add_r: &[[f64; 4]],
    ) -> (Vec<f64>, Vec<f64>) {
        let n = trace.n;
        let mut d_in_l = vec![0.0_f64; n];
        let mut d_in_r = vec![0.0_f64; n];
        if !self.active || !trace.active || n == 0 {
            return (d_in_l, d_in_r);
        }
        for local_t in (0..n).rev() {
            let (gl, gr) = self.step_reverse_subframe_at_global(
                model,
                trace,
                local_t,
                frame_start + local_t,
                d_cb_add_l,
                d_cb_add_r,
            );
            d_in_l[local_t] = gl;
            d_in_r[local_t] = gr;
        }
        (d_in_l, d_in_r)
    }
}

impl CrossbarForwardStream {
    /// Evaluates one forward chunk `[0..n)` advancing `self`'s boundary state cleanly in-place
    /// and returning the chunk's compact [`CrossbarForwardTrace`].
    pub(crate) fn eval_chunk_and_advance(
        &mut self,
        model: &SonaModelF64,
        in_l: &[f64],
        in_r: &[f64],
    ) -> CrossbarForwardTrace {
        let n = in_l.len().min(in_r.len());
        let q_c = self.st.q_count;
        if !self.active || n == 0 {
            self.frame += n;
            return CrossbarForwardTrace {
                n,
                q_count: q_c,
                sample_rate_hz: self.st.sr_core,
                include_stereo_phase: self.st.include_stereo_phase,
                os2x: false,
                active: false,
                dc_pole: self.st.dc_pole,
                dc_gain: self.st.dc_gain,
                alpha_i: self.st.alpha_i,
                alpha_q: self.st.alpha_q,
                iq_lr: Vec::new(),
                op_p_feat: Vec::new(),
                cb_add_l: vec![[0.0; 4]; q_c * n],
                cb_add_r: vec![[0.0; 4]; q_c * n],
            };
        }
        let mut replay = Self {
            st: self.st,
            active: self.active,
            frame: self.frame,
            dc_px: self.dc_px,
            dc_py: self.dc_py,
            s0_i_l: self.s0_i_l,
            s1_i_l: self.s1_i_l,
            s0_q_l: self.s0_q_l,
            s1_q_l: self.s1_q_l,
            s0_i_r: self.s0_i_r,
            s1_i_r: self.s1_i_r,
            s0_q_r: self.s0_q_r,
            s1_q_r: self.s1_q_r,
            q_prev_l: self.q_prev_l,
            q_prev_r: self.q_prev_r,
            t1: self.t1.clone(),
            iq_lr: Vec::with_capacity(n),
            op_p_feat: Vec::with_capacity(n),
            cb_add_l: Vec::new(),
            cb_add_r: Vec::new(),
        };
        let mut by_frame_l = vec![[0.0_f64; 4]; n * q_c];
        let mut by_frame_r = vec![[0.0_f64; 4]; n * q_c];
        let mut row_l = [[0.0_f64; 4]; 10];
        let mut row_r = [[0.0_f64; 4]; 10];
        for t in 0..n {
            replay.step_subframe(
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
        self.restore_boundary(&replay.snapshot_boundary());
        replay.finish_trace_for_len(n, &by_frame_l, &by_frame_r)
    }
}

/// Evaluates one open-loop crossbar chunk `[frame_start .. frame_start + n]` starting from
/// `boundary` (and updating `boundary` to chunk exit).
#[allow(dead_code)]
pub(crate) fn eval_crossbar_forward_chunk(
    model: &SonaModelF64,
    in_l: &[f64],
    in_r: &[f64],
    q_count: usize,
    include_stereo_phase: bool,
    sr_core: f64,
    boundary: &mut CrossbarStreamBoundary,
) -> CrossbarForwardTrace {
    let n = in_l.len().min(in_r.len());
    let q_c = q_count.clamp(1, 10);
    let mut stream = CrossbarForwardStream::new(model, q_c, include_stereo_phase, sr_core, n, true);
    stream.restore_boundary(boundary);
    if !stream.active || n == 0 {
        stream.frame += n;
        *boundary = stream.snapshot_boundary();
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
    *boundary = stream.snapshot_boundary();
    stream.finish_trace_for_len(n, &by_frame_l, &by_frame_r)
}

/// Runs reverse crossbar BPTT over a chunk trace starting at global core index `frame_start`,
/// updating `rev_carry` backwards and returning `(chunk_grads, d_cux_l, d_cux_r)`.
#[allow(dead_code)]
pub(crate) fn assemble_crossbar_adjoint_chunk(
    model: &SonaModelF64,
    trace: &CrossbarForwardTrace,
    frame_start: usize,
    d_cb_add_l: &[[f64; 4]],
    d_cb_add_r: &[[f64; 4]],
    rev_carry: &mut CrossbarReverseCarry,
) -> (CrossbarGrads, Vec<f64>, Vec<f64>) {
    let n = trace.n;
    let mut d_in_l = vec![0.0_f64; n];
    let mut d_in_r = vec![0.0_f64; n];
    if !trace.active || n == 0 {
        return (CrossbarGrads::default(), d_in_l, d_in_r);
    }
    let mut rev = CrossbarReverseStream::new(model, trace);
    rev.restore_reverse_carry(rev_carry);
    for local_t in (0..n).rev() {
        let (gl, gr) = rev.step_reverse_subframe_at_global(
            model,
            trace,
            local_t,
            frame_start + local_t,
            d_cb_add_l,
            d_cb_add_r,
        );
        d_in_l[local_t] = gl;
        d_in_r[local_t] = gr;
    }
    *rev_carry = rev.snapshot_reverse_carry();
    (rev.into_grads(), d_in_l, d_in_r)
}

/// Accumulates chunk-local [`CrossbarGrads`] into `dst`.
#[allow(dead_code)]
pub(crate) fn accumulate_crossbar_grads(dst: &mut CrossbarGrads, src: &CrossbarGrads) {
    for l in 0..4 {
        dst.d_phasor_freq_hz[l] += src.d_phasor_freq_hz[l];
        dst.d_phasor_stereo_phase[l] += src.d_phasor_stereo_phase[l];
    }
    for j in 0..2 {
        dst.d_crossbar_op_gains[j] += src.d_crossbar_op_gains[j];
    }
    for r in 0..3 {
        for l in 0..4 {
            dst.d_carrier_basis_w[r][l] += src.d_carrier_basis_w[r][l];
        }
    }
    for q in 0..10 {
        for l in 0..4 {
            dst.d_op_p_to_core[q][l] += src.d_op_p_to_core[q][l];
            dst.d_phasor_to_core[q][l] += src.d_phasor_to_core[q][l];
        }
    }
    for i in 0..16 {
        for c in 0..2 {
            dst.d_opt_to_lr[i][c] += src.d_opt_to_lr[i][c];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::assemble_crossbar_adjoint;
    use super::super::super::eval_crossbar_forward_at_rate;
    use super::*;

    #[test]
    fn test_crossbar_streaming_chunk_matches_monolithic_to_machine_precision() {
        let n = 197_usize;
        let q_c = 6_usize;
        let sr = 96_000.0_f64;
        let mut m = SonaModelF64::new(48_000.0);
        m.phasor_freq_hz = [-120.0, 220.0, -480.0, 880.0];
        m.phasor_init_phase_q32 = [0x1200_0000, 0x4000_0000, 0x8000_0000, 0xC000_0000];
        m.phasor_stereo_phase = [0.25, -0.45, 0.65, -0.35];
        m.crossbar_op_gains = [0.75, 0.4];
        m.carrier_basis_w = [
            [0.6, 0.3, -0.25, 0.4],
            [-0.2, 0.5, 0.35, -0.3],
            [0.15, -0.2, 0.45, 0.25],
        ];
        for q in 0..6 {
            let s = 0.25 / ((q + 1) as f64);
            m.op_p_to_core[q] = [s, -0.5 * s, 0.75 * s, -0.25 * s];
            m.phasor_to_core[q] = [0.8 * s, 0.6 * s, -0.5 * s, 0.4 * s];
        }
        let u_l: Vec<f64> = (0..n).map(|t| 0.45 * ((t as f64) * 0.17).sin()).collect();
        let u_r: Vec<f64> = (0..n).map(|t| -0.38 * ((t as f64) * 0.23).cos()).collect();
        let d_l: Vec<[f64; 4]> = (0..q_c * n)
            .map(|i| {
                let s = ((i + 1) as f64) * 0.013;
                [s.sin(), s.cos(), (2.0 * s).sin(), -(0.5 * s).cos()]
            })
            .collect();
        let d_r: Vec<[f64; 4]> = (0..q_c * n)
            .map(|i| {
                let s = ((i + 3) as f64) * 0.019;
                [s.cos(), -s.sin(), -(1.5 * s).cos(), (0.7 * s).sin()]
            })
            .collect();

        let mono_tr = eval_crossbar_forward_at_rate(&m, &u_l, &u_r, q_c, true, sr);
        let mut mono_gl = vec![0.0_f64; n];
        let mut mono_gr = vec![0.0_f64; n];
        let mono_g = assemble_crossbar_adjoint(
            &m,
            &mono_tr,
            &d_l,
            &d_r,
            Some(&mut mono_gl),
            Some(&mut mono_gr),
        );

        let splits = [0_usize, 37, 119, n];
        let initial = CrossbarForwardStream::new(&m, q_c, true, sr, 0, false).snapshot_boundary();
        let mut b_cur = initial;
        let mut b_snaps = Vec::new();
        for w in splits.windows(2) {
            let (s, e) = (w[0], w[1]);
            b_snaps.push((s, e, b_cur.clone()));
            let tr =
                eval_crossbar_forward_chunk(&m, &u_l[s..e], &u_r[s..e], q_c, true, sr, &mut b_cur);
            for q in 0..q_c {
                for lt in 0..(e - s) {
                    let m_idx = q * n + s + lt;
                    let c_idx = q * (e - s) + lt;
                    for d in 0..4 {
                        assert!((mono_tr.cb_add_l[m_idx][d] - tr.cb_add_l[c_idx][d]).abs() < 1e-14);
                        assert!((mono_tr.cb_add_r[m_idx][d] - tr.cb_add_r[c_idx][d]).abs() < 1e-14);
                    }
                }
            }
        }

        let mut rev_carry = CrossbarReverseCarry::default();
        let mut st_gl = vec![0.0_f64; n];
        let mut st_gr = vec![0.0_f64; n];
        let mut st_grads = CrossbarGrads::default();
        for (s, e, b_in) in b_snaps.into_iter().rev() {
            let mut b_tmp = b_in;
            let tr =
                eval_crossbar_forward_chunk(&m, &u_l[s..e], &u_r[s..e], q_c, true, sr, &mut b_tmp);
            let cl = e - s;
            let mut c_dl = vec![[0.0_f64; 4]; q_c * cl];
            let mut c_dr = vec![[0.0_f64; 4]; q_c * cl];
            for q in 0..q_c {
                c_dl[q * cl..(q + 1) * cl].copy_from_slice(&d_l[q * n + s..q * n + e]);
                c_dr[q * cl..(q + 1) * cl].copy_from_slice(&d_r[q * n + s..q * n + e]);
            }
            let (cg, gl, gr) =
                assemble_crossbar_adjoint_chunk(&m, &tr, s, &c_dl, &c_dr, &mut rev_carry);
            accumulate_crossbar_grads(&mut st_grads, &cg);
            st_gl[s..e].copy_from_slice(&gl);
            st_gr[s..e].copy_from_slice(&gr);
        }

        for i in 0..n {
            assert!((mono_gl[i] - st_gl[i]).abs() < 1e-14);
            assert!((mono_gr[i] - st_gr[i]).abs() < 1e-14);
        }
        for l in 0..4 {
            assert!((mono_g.d_phasor_freq_hz[l] - st_grads.d_phasor_freq_hz[l]).abs() < 1e-13);
            assert!(
                (mono_g.d_phasor_stereo_phase[l] - st_grads.d_phasor_stereo_phase[l]).abs() < 1e-13
            );
        }
    }
}
