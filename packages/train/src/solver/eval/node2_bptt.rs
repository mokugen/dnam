//! Double-precision (`f64`) `Node 2` Step 1 (`T_dense`, AP-chained `L_modal`, `G_di` PDC alignment)
//! and Step 2 (`T_sparse_ER` fractional delay + one-pole damping) forward evaluation and exact
//! reverse-mode BPTT with chunk-boundary state carry (`ADR-0030`, `ref[dsp.op-m.kautz.tier-allocation]`,
//! `ref[dsp.op-m.kautz.er-sparse-bank]`).

use core::f64::consts::{LN_2, PI, TAU};

use dnam_kernels::{
    ER_SPARSE_MAX_DELAY_INT, ER_SPARSE_RING_CAP, ER_SPARSE_RING_MASK, L_MODAL_MAX_K, L_MODAL_MIN_K,
    MAX_PARALRU_R_F32, MIN_TPT_G,
};

use crate::solver::model::{
    LModalBiquadF64, NUM_L_MODAL_BIQUADS_ULTRA, NUM_SPARSE_ER_TAPS_ULTRA, NUM_T_DENSE_TAPS_ULTRA,
    SparseErTapF64,
};

/// Power-of-two `u_1x` PDC ring capacity (`64` frames, matching `dnam-vm` `U1X_PDC_RING_CAP`).
pub const U1X_RING_CAP: usize = 64;
const U1X_RING_MASK: usize = U1X_RING_CAP - 1;
/// Power-of-two `s_core` early-FIR ring capacity (`128` frames, matching `T_DENSE_RING_CAP`).
pub const S_CORE_RING_CAP: usize = 128;
const S_CORE_RING_MASK: usize = S_CORE_RING_CAP - 1;

const LOG2_10_F64: f64 = 3.321_928_094_887_362_6;

/// Exact parameter gradients for one AP-chained `L_modal` biquad.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LModalBiquadGradsF64 {
    /// Gradient wrt `log2_fc_hz`.
    pub log2_fc_hz: f64,
    /// Gradient wrt passive damping `k`.
    pub k: f64,
    /// Gradient wrt input excitation scale `b_gamma`.
    pub b_gamma: f64,
    /// Gradient wrt Left LP readout weight.
    pub w_lp_l: f64,
    /// Gradient wrt Right LP readout weight.
    pub w_lp_r: f64,
    /// Gradient wrt Left BP readout weight.
    pub w_bp_l: f64,
    /// Gradient wrt Right BP readout weight.
    pub w_bp_r: f64,
}

impl LModalBiquadGradsF64 {
    /// Accumulates `rhs` into `self`.
    #[inline]
    pub fn add_assign(&mut self, rhs: &Self) {
        self.log2_fc_hz += rhs.log2_fc_hz;
        self.k += rhs.k;
        self.b_gamma += rhs.b_gamma;
        self.w_lp_l += rhs.w_lp_l;
        self.w_lp_r += rhs.w_lp_r;
        self.w_bp_l += rhs.w_bp_l;
        self.w_bp_r += rhs.w_bp_r;
    }
}

/// Exact parameter gradients for one `T_sparse_ER` reflection tap.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SparseErTapGradsF64 {
    /// Gradient wrt `delay_samples_48k`.
    pub delay_samples_48k: f64,
    /// Gradient wrt `gain_l`.
    pub gain_l: f64,
    /// Gradient wrt `gain_r`.
    pub gain_r: f64,
    /// Gradient wrt `damp_log2_fc_hz`.
    pub damp_log2_fc_hz: f64,
}

impl SparseErTapGradsF64 {
    /// Accumulates `rhs` into `self`.
    #[inline]
    pub fn add_assign(&mut self, rhs: &Self) {
        self.delay_samples_48k += rhs.delay_samples_48k;
        self.gain_l += rhs.gain_l;
        self.gain_r += rhs.gain_r;
        self.damp_log2_fc_hz += rhs.damp_log2_fc_hz;
    }
}

/// Heap-boxed recursive `Node 2` Step 1 + Step 2 state carried across chunk boundaries.
#[derive(Clone, Debug, PartialEq)]
pub struct Node2CabAndErStateF64 {
    /// `u_1x` PDC delay ring `[pos][L, R]`.
    pub u_1x_ring: Box<[[f64; 2]; U1X_RING_CAP]>,
    /// Next write cursor for `u_1x_ring`.
    pub u_1x_pos: usize,
    /// `s_core` early-FIR ring `[pos][L, R]`.
    pub s_core_ring: Box<[[f64; 2]; S_CORE_RING_CAP]>,
    /// Next write cursor for `s_core_ring`.
    pub s_core_pos: usize,
    /// AP-chained `L_modal` integrator `s1` `[biquad][L, R]`.
    pub l_modal_s1: Box<[[f64; 2]; NUM_L_MODAL_BIQUADS_ULTRA]>,
    /// AP-chained `L_modal` integrator `s2` `[biquad][L, R]`.
    pub l_modal_s2: Box<[[f64; 2]; NUM_L_MODAL_BIQUADS_ULTRA]>,
    /// `s_cab` early-reflection ring `[pos][L, R]`.
    pub s_cab_ring: Box<[[f64; 2]; ER_SPARSE_RING_CAP]>,
    /// Next write cursor for `s_cab_ring`.
    pub s_cab_pos: usize,
    /// `T_sparse_ER` 1-pole damping state `[tap][L, R]`.
    pub er_damp: Box<[[f64; 2]; NUM_SPARSE_ER_TAPS_ULTRA]>,
}

impl Default for Node2CabAndErStateF64 {
    fn default() -> Self {
        Self {
            u_1x_ring: Box::new([[0.0; 2]; U1X_RING_CAP]),
            u_1x_pos: 0,
            s_core_ring: Box::new([[0.0; 2]; S_CORE_RING_CAP]),
            s_core_pos: 0,
            l_modal_s1: Box::new([[0.0; 2]; NUM_L_MODAL_BIQUADS_ULTRA]),
            l_modal_s2: Box::new([[0.0; 2]; NUM_L_MODAL_BIQUADS_ULTRA]),
            s_cab_ring: Box::new([[0.0; 2]; ER_SPARSE_RING_CAP]),
            s_cab_pos: 0,
            er_damp: Box::new([[0.0; 2]; NUM_SPARSE_ER_TAPS_ULTRA]),
        }
    }
}

/// Resolved `L_modal` biquad coefficients for one evaluation run.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ResolvedLModalF64 {
    pub g: f64,
    pub dg_dlog2: f64,
    pub k: f64,
    pub k_open: bool,
    pub a1: f64,
    pub a2: f64,
    pub a3: f64,
    pub two_k: f64,
    pub b_gamma: f64,
    pub w_lp_raw: [f64; 2],
    pub w_bp_raw: [f64; 2],
    pub w_lp: [f64; 2],
    pub w_bp: [f64; 2],
}

impl ResolvedLModalF64 {
    /// Hydrates `f64` ZDF `TPT-SVF` coefficients matching `dnam_kernels::ApModalBank8` and
    /// `dnam_vm::graph::slab::hot_tiers::LModalColdMeta::load_bank_from_wire`.
    #[must_use]
    pub(crate) fn from_biquad(b: &LModalBiquadF64, host_rate_hz: f64) -> Self {
        let max_fc = (0.48 * host_rate_hz).max(10.0);
        let raw_fc = 2.0_f64.powf(b.log2_fc_hz);
        let fc_open = raw_fc > 10.0 && raw_fc < max_fc;
        let fc = raw_fc.clamp(10.0, max_fc);
        let theta = PI * fc / host_rate_hz;
        let g_raw = theta.tan();
        let min_g = f64::from(MIN_TPT_G);
        let g = g_raw.clamp(min_g, 64.0);
        let dg_dlog2 = if fc_open && g_raw > min_g && g_raw < 64.0 {
            (1.0 + g * g) * theta * LN_2
        } else {
            0.0
        };
        let min_k = f64::from(L_MODAL_MIN_K);
        let max_k = f64::from(L_MODAL_MAX_K);
        let k = b.k.clamp(min_k, max_k);
        let k_open = b.k > min_k && b.k < max_k;
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let bg = b.b_gamma.clamp(-64.0, 64.0);
        let w_lp_raw = [b.w_lp_l, b.w_lp_r];
        let w_bp_raw = [b.w_bp_l, b.w_bp_r];
        Self {
            g,
            dg_dlog2,
            k,
            k_open,
            a1,
            a2,
            a3,
            two_k: 2.0 * k,
            b_gamma: bg,
            w_lp_raw,
            w_bp_raw,
            w_lp: [
                (bg * b.w_lp_l).clamp(-64.0, 64.0),
                (bg * b.w_lp_r).clamp(-64.0, 64.0),
            ],
            w_bp: [
                (bg * b.w_bp_l).clamp(-64.0, 64.0),
                (bg * b.w_bp_r).clamp(-64.0, 64.0),
            ],
        }
    }
}

/// Resolved `T_sparse_ER` tap parameters for one evaluation run.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ResolvedSparseErTapF64 {
    pub active: bool,
    pub d_int: usize,
    pub frac: f64,
    pub d_open: bool,
    pub scale_48k: f64,
    pub gain: [f64; 2],
    pub has_damp: bool,
    pub damp_p: f64,
    pub dp_dlog2: f64,
}

impl ResolvedSparseErTapF64 {
    /// Hydrates one `T_sparse_ER` tap matching `dnam_vm::graph::pooled_bus::SparseErBank8Hot`.
    #[must_use]
    pub(crate) fn from_tap(t: &SparseErTapF64, host_rate_hz: f64) -> Self {
        let scale_48k = host_rate_hz / 48_000.0;
        let d48 = t.delay_samples_48k.clamp(0.0, 2_048.0);
        let gl = t.gain_l.clamp(-8.0, 8.0);
        let gr = t.gain_r.clamp(-8.0, 8.0);
        if d48 <= 0.0 || (gl == 0.0 && gr == 0.0) {
            return Self::default();
        }
        let max_d = (ER_SPARSE_MAX_DELAY_INT - 2) as f64;
        let d_raw = d48 * scale_48k;
        let d_host = d_raw.clamp(1.0, max_d);
        let d_int = d_host.floor() as usize;
        let frac = d_host - (d_int as f64);
        let d_open = d_raw > 1.0 && d_raw < max_d;

        let (has_damp, damp_p, dp_dlog2) =
            if t.damp_log2_fc_hz.is_finite() && t.damp_log2_fc_hz > 0.0 {
                let log2_c = t.damp_log2_fc_hz.clamp(LOG2_10_F64, 18.0);
                let fc_open = t.damp_log2_fc_hz > LOG2_10_F64 && t.damp_log2_fc_hz < 18.0;
                let fc = 2.0_f64.powf(log2_c);
                let raw_p = (-TAU * fc / host_rate_hz).exp();
                let max_p = f64::from(MAX_PARALRU_R_F32);
                let p = raw_p.clamp(0.0, max_p);
                let dp = if fc_open && raw_p > 0.0 && raw_p < max_p {
                    -p * (TAU * fc / host_rate_hz) * LN_2
                } else {
                    0.0
                };
                (p > 0.0, p, dp)
            } else {
                (false, 0.0, 0.0)
            };
        Self {
            active: true,
            d_int,
            frac,
            d_open,
            scale_48k,
            gain: [gl, gr],
            has_damp,
            damp_p,
            dp_dlog2,
        }
    }
}

/// Compact per-host-frame tape for `Node 2` Step 1 + Step 2 exact reverse BPTT.
#[derive(Clone, Debug)]
pub(crate) struct Node2FrameRec {
    pub u_1x_pos: usize,
    pub u_pdc: [f64; 2],
    pub s_core_pos: usize,
    pub s_core_hist: Vec<[f64; 2]>,
    pub modal_u_in: Vec<[f64; 2]>,
    pub modal_s1_prev: Vec<[f64; 2]>,
    pub modal_s2_prev: Vec<[f64; 2]>,
    pub modal_v1: Vec<[f64; 2]>,
    pub modal_v2: Vec<[f64; 2]>,
    pub s_cab_pos: usize,
    pub er_x0: Vec<[f64; 2]>,
    pub er_x1: Vec<[f64; 2]>,
    pub er_raw: Vec<[f64; 2]>,
    pub er_damp_prev: Vec<[f64; 2]>,
    pub er_y: Vec<[f64; 2]>,
}

/// Inputs for `Node 2` Step 1 (`s_cab = (I + T_dense + L_modal)*s_core + G_di*u_1x[n - pdc]`).
pub(crate) struct Node2Step1Params<'a> {
    pub n_dense: usize,
    pub t_dense_l: &'a [f64; NUM_T_DENSE_TAPS_ULTRA],
    pub t_dense_r: &'a [f64; NUM_T_DENSE_TAPS_ULTRA],
    pub n_modal: usize,
    pub l_modal: &'a [ResolvedLModalF64],
    pub g_di_lr: [f64; 2],
    pub pdc_samples: usize,
    pub mono_fast: bool,
}

/// Evaluates `Node 2` Step 1 + Step 2 `T_sparse_ER` for one host frame, returning
/// `(s_cab, er_acc)` and optionally recording a [`Node2FrameRec`] for exact reverse BPTT.
pub(crate) fn step_node2_cab_and_er_forward(
    state: &mut Node2CabAndErStateF64,
    s_core: [f64; 2],
    u_1x_in: [f64; 2],
    s1p: &Node2Step1Params<'_>,
    er_taps: &[ResolvedSparseErTapF64],
    record: bool,
) -> ([f64; 2], [f64; 2], Option<Node2FrameRec>) {
    let mono = s1p.mono_fast;
    let num_ch = if mono { 1 } else { 2 };

    // 1. Write u_1x[n] and read PDC-aligned u_1x[n - pdc].
    let u_pos = state.u_1x_pos;
    let u_in = if mono { [u_1x_in[0]; 2] } else { u_1x_in };
    state.u_1x_ring[u_pos] = u_in;
    let pdc_idx = u_pos.wrapping_sub(s1p.pdc_samples) & U1X_RING_MASK;
    let u_pdc = state.u_1x_ring[pdc_idx];
    state.u_1x_pos = (u_pos + 1) & U1X_RING_MASK;

    // 2. Evaluate T_dense causal FIR (lag 1..=n_dense) BEFORE pushing s_core[n].
    let sc_pos = state.s_core_pos;
    let mut t_dense = [0.0_f64; 2];
    let mut s_core_hist = if record {
        Vec::with_capacity(s1p.n_dense)
    } else {
        Vec::new()
    };
    for i in 0..s1p.n_dense {
        let idx = sc_pos.wrapping_sub(1 + i) & S_CORE_RING_MASK;
        let h = state.s_core_ring[idx];
        t_dense[0] += s1p.t_dense_l[i] * h[0];
        if !mono {
            t_dense[1] += s1p.t_dense_r[i] * h[1];
        }
        if record {
            s_core_hist.push(h);
        }
    }
    if mono {
        t_dense[1] = t_dense[0];
    }
    let sc_in = if mono { [s_core[0]; 2] } else { s_core };
    state.s_core_ring[sc_pos] = sc_in;
    state.s_core_pos = (sc_pos + 1) & S_CORE_RING_MASK;

    // 3. Evaluate AP-chained L_modal (`0..n_modal`).
    let mut modal_u_in = if record {
        Vec::with_capacity(s1p.n_modal)
    } else {
        Vec::new()
    };
    let mut modal_s1_prev = if record {
        Vec::with_capacity(s1p.n_modal)
    } else {
        Vec::new()
    };
    let mut modal_s2_prev = if record {
        Vec::with_capacity(s1p.n_modal)
    } else {
        Vec::new()
    };
    let mut modal_v1 = if record {
        Vec::with_capacity(s1p.n_modal)
    } else {
        Vec::new()
    };
    let mut modal_v2 = if record {
        Vec::with_capacity(s1p.n_modal)
    } else {
        Vec::new()
    };
    let mut u_ap = sc_in;
    let mut l_modal = [0.0_f64; 2];
    for j in 0..s1p.n_modal {
        let m = &s1p.l_modal[j];
        let s1p_j = state.l_modal_s1[j];
        let s2p_j = state.l_modal_s2[j];
        let mut v1_j = [0.0_f64; 2];
        let mut v2_j = [0.0_f64; 2];
        let u_cur = u_ap;
        for ch in 0..num_ch {
            let v3 = u_cur[ch] - s2p_j[ch];
            let v1 = m.a1 * s1p_j[ch] + m.a2 * v3;
            let v2 = s2p_j[ch] + m.a2 * s1p_j[ch] + m.a3 * v3;
            state.l_modal_s1[j][ch] = 2.0 * v1 - s1p_j[ch];
            state.l_modal_s2[j][ch] = 2.0 * v2 - s2p_j[ch];
            u_ap[ch] = u_cur[ch] - m.two_k * v1;
            l_modal[ch] += m.w_lp[ch] * v2 + m.w_bp[ch] * v1;
            v1_j[ch] = v1;
            v2_j[ch] = v2;
        }
        if record {
            modal_u_in.push(u_cur);
            modal_s1_prev.push(s1p_j);
            modal_s2_prev.push(s2p_j);
            modal_v1.push(v1_j);
            modal_v2.push(v2_j);
        }
    }
    if mono {
        l_modal[1] = l_modal[0];
    }

    let s_cab_l = sc_in[0] + t_dense[0] + l_modal[0] + s1p.g_di_lr[0] * u_pdc[0];
    let s_cab_r = if mono {
        s_cab_l
    } else {
        sc_in[1] + t_dense[1] + l_modal[1] + s1p.g_di_lr[1] * u_pdc[1]
    };
    let s_cab = [s_cab_l, s_cab_r];

    // 4. Write s_cab to shared 1,024-sample ring and evaluate T_sparse_ER (`0..er_taps.len()`).
    let cab_pos = state.s_cab_pos;
    state.s_cab_ring[cab_pos] = s_cab;
    state.s_cab_pos = (cab_pos + 1) & ER_SPARSE_RING_MASK;

    let n_er = er_taps.len();
    let mut er_x0 = if record {
        Vec::with_capacity(n_er)
    } else {
        Vec::new()
    };
    let mut er_x1 = if record {
        Vec::with_capacity(n_er)
    } else {
        Vec::new()
    };
    let mut er_raw = if record {
        Vec::with_capacity(n_er)
    } else {
        Vec::new()
    };
    let mut er_damp_prev = if record {
        Vec::with_capacity(n_er)
    } else {
        Vec::new()
    };
    let mut er_y = if record {
        Vec::with_capacity(n_er)
    } else {
        Vec::new()
    };
    let mut er_acc = [0.0_f64; 2];
    for (i, tap) in er_taps.iter().enumerate() {
        if !tap.active {
            if record {
                er_x0.push([0.0; 2]);
                er_x1.push([0.0; 2]);
                er_raw.push([0.0; 2]);
                er_damp_prev.push([0.0; 2]);
                er_y.push([0.0; 2]);
            }
            continue;
        }
        let idx0 = cab_pos.wrapping_sub(tap.d_int) & ER_SPARSE_RING_MASK;
        let idx1 = cab_pos.wrapping_sub(tap.d_int + 1) & ER_SPARSE_RING_MASK;
        let x0 = state.s_cab_ring[idx0];
        let x1 = state.s_cab_ring[idx1];
        let dp = state.er_damp[i];
        let mut raw = [0.0_f64; 2];
        let mut y = [0.0_f64; 2];
        for ch in 0..num_ch {
            raw[ch] = x0[ch] + tap.frac * (x1[ch] - x0[ch]);
            if tap.has_damp {
                let s = (1.0 - tap.damp_p) * raw[ch] + tap.damp_p * dp[ch];
                state.er_damp[i][ch] = s;
                y[ch] = s;
            } else {
                y[ch] = raw[ch];
            }
            er_acc[ch] += tap.gain[ch] * y[ch];
        }
        if record {
            er_x0.push(x0);
            er_x1.push(x1);
            er_raw.push(raw);
            er_damp_prev.push(dp);
            er_y.push(y);
        }
    }
    if mono {
        er_acc[1] = er_acc[0];
    }

    let rec = if record {
        Some(Node2FrameRec {
            u_1x_pos: u_pos,
            u_pdc,
            s_core_pos: sc_pos,
            s_core_hist,
            modal_u_in,
            modal_s1_prev,
            modal_s2_prev,
            modal_v1,
            modal_v2,
            s_cab_pos: cab_pos,
            er_x0,
            er_x1,
            er_raw,
            er_damp_prev,
            er_y,
        })
    } else {
        None
    };
    (s_cab, er_acc, rec)
}

/// Output gradients accumulated by [`step_node2_cab_and_er_reverse`].
pub(crate) struct Node2StepGradsMut<'a> {
    pub g_di_lr: &'a mut [f64; 2],
    pub t_dense_l: &'a mut [f64; NUM_T_DENSE_TAPS_ULTRA],
    pub t_dense_r: &'a mut [f64; NUM_T_DENSE_TAPS_ULTRA],
    pub l_modal: &'a mut [LModalBiquadGradsF64; NUM_L_MODAL_BIQUADS_ULTRA],
    pub t_sparse_er: &'a mut [SparseErTapGradsF64; NUM_SPARSE_ER_TAPS_ULTRA],
}

/// Exact reverse-mode step matching [`step_node2_cab_and_er_forward`], returning
/// `(adj_s_core, adj_u_1x_in)`.
pub(crate) fn step_node2_cab_and_er_reverse(
    adj_state: &mut Node2CabAndErStateF64,
    rec: &Node2FrameRec,
    adj_s_cab_direct: [f64; 2],
    adj_er_acc_in: [f64; 2],
    s1p: &Node2Step1Params<'_>,
    er_taps: &[ResolvedSparseErTapF64],
    grads: &mut Node2StepGradsMut<'_>,
) -> ([f64; 2], [f64; 2]) {
    let mono = s1p.mono_fast;
    let num_ch = if mono { 1 } else { 2 };

    // 1. Reverse T_sparse_ER + s_cab_ring write
    let adj_er = if mono {
        [adj_er_acc_in[0] + adj_er_acc_in[1], 0.0]
    } else {
        adj_er_acc_in
    };
    let cab_pos = rec.s_cab_pos;
    for (i, tap) in er_taps.iter().enumerate() {
        if !tap.active {
            continue;
        }
        let idx0 = cab_pos.wrapping_sub(tap.d_int) & ER_SPARSE_RING_MASK;
        let idx1 = cab_pos.wrapping_sub(tap.d_int + 1) & ER_SPARSE_RING_MASK;
        for ch in 0..num_ch {
            let ae = adj_er[ch];
            if ch == 0 {
                grads.t_sparse_er[i].gain_l += ae * rec.er_y[i][0];
            } else {
                grads.t_sparse_er[i].gain_r += ae * rec.er_y[i][1];
            }
            let adj_y = ae * tap.gain[ch];
            let adj_raw = if tap.has_damp {
                let adj_s = adj_y + adj_state.er_damp[i][ch];
                grads.t_sparse_er[i].damp_log2_fc_hz +=
                    adj_s * (rec.er_damp_prev[i][ch] - rec.er_raw[i][ch]) * tap.dp_dlog2;
                adj_state.er_damp[i][ch] = tap.damp_p * adj_s;
                (1.0 - tap.damp_p) * adj_s
            } else {
                adj_y
            };
            if tap.d_open {
                grads.t_sparse_er[i].delay_samples_48k +=
                    adj_raw * (rec.er_x1[i][ch] - rec.er_x0[i][ch]) * tap.scale_48k;
            }
            adj_state.s_cab_ring[idx0][ch] += adj_raw * (1.0 - tap.frac);
            adj_state.s_cab_ring[idx1][ch] += adj_raw * tap.frac;
        }
    }

    let adj_cab_ring = core::mem::take(&mut adj_state.s_cab_ring[cab_pos]);
    let adj_s_cab = if mono {
        [
            adj_s_cab_direct[0] + adj_s_cab_direct[1] + adj_cab_ring[0],
            0.0,
        ]
    } else {
        [
            adj_s_cab_direct[0] + adj_cab_ring[0],
            adj_s_cab_direct[1] + adj_cab_ring[1],
        ]
    };

    // 2. Reverse s_cab = s_core + t_dense + l_modal + g_di * u_pdc
    let mut adj_u_pdc = [0.0_f64; 2];
    for ch in 0..num_ch {
        grads.g_di_lr[ch] += adj_s_cab[ch] * rec.u_pdc[ch];
        adj_u_pdc[ch] = adj_s_cab[ch] * s1p.g_di_lr[ch];
    }

    // 3. Reverse AP-chained L_modal (j = n_modal - 1 ..= 0)
    let mut adj_u_ap = [0.0_f64; 2];
    for j in (0..s1p.n_modal).rev() {
        let m = &s1p.l_modal[j];
        let u_cur = rec.modal_u_in[j];
        let s1p_j = rec.modal_s1_prev[j];
        let s2p_j = rec.modal_s2_prev[j];
        let v1_j = rec.modal_v1[j];
        let v2_j = rec.modal_v2[j];
        let mut prev_adj_u = [0.0_f64; 2];
        for ch in 0..num_ch {
            let asc = adj_s_cab[ch];
            grads.l_modal[j].b_gamma +=
                asc * (m.w_lp_raw[ch] * v2_j[ch] + m.w_bp_raw[ch] * v1_j[ch]);
            if ch == 0 {
                grads.l_modal[j].w_lp_l += asc * m.b_gamma * v2_j[0];
                grads.l_modal[j].w_bp_l += asc * m.b_gamma * v1_j[0];
            } else {
                grads.l_modal[j].w_lp_r += asc * m.b_gamma * v2_j[1];
                grads.l_modal[j].w_bp_r += asc * m.b_gamma * v1_j[1];
            }
            let alp = asc * m.w_lp[ch];
            let abp = asc * m.w_bp[ch];
            let au_next = adj_u_ap[ch];
            if m.k_open {
                grads.l_modal[j].k += -2.0 * au_next * v1_j[ch];
            }
            let psi1 = adj_state.l_modal_s1[j][ch];
            let psi2 = adj_state.l_modal_s2[j][ch];
            let adj_v1 = abp - m.two_k * au_next + 2.0 * psi1;
            let adj_v2 = alp + 2.0 * psi2;
            let adj_v3 = m.a2 * adj_v1 + m.a3 * adj_v2;
            prev_adj_u[ch] = au_next + adj_v3;
            adj_state.l_modal_s1[j][ch] = m.a1 * adj_v1 + m.a2 * adj_v2 - psi1;
            adj_state.l_modal_s2[j][ch] = adj_v2 - adj_v3 - psi2;

            let v3 = u_cur[ch] - s2p_j[ch];
            let adj_a1 = s1p_j[ch] * adj_v1;
            let adj_a2 = v3 * adj_v1 + s1p_j[ch] * adj_v2;
            let adj_a3 = v3 * adj_v2;
            let adj_a2_tot = adj_a2 + m.g * adj_a3;
            let adj_a1_tot = adj_a1 + m.g * adj_a2_tot;
            let a1_sq = m.a1 * m.a1;
            let adj_g = m.a2 * adj_a3 + m.a1 * adj_a2_tot - a1_sq * (2.0 * m.g + m.k) * adj_a1_tot;
            let adj_k = -a1_sq * m.g * adj_a1_tot;
            grads.l_modal[j].log2_fc_hz += adj_g * m.dg_dlog2;
            if m.k_open {
                grads.l_modal[j].k += adj_k;
            }
        }
        adj_u_ap = prev_adj_u;
    }

    // 4. Reverse s_core_ring push & T_dense causal FIR
    let sc_pos = rec.s_core_pos;
    let adj_sc_ring = core::mem::take(&mut adj_state.s_core_ring[sc_pos]);
    for i in 0..s1p.n_dense {
        let idx = sc_pos.wrapping_sub(1 + i) & S_CORE_RING_MASK;
        grads.t_dense_l[i] += adj_s_cab[0] * rec.s_core_hist[i][0];
        adj_state.s_core_ring[idx][0] += adj_s_cab[0] * s1p.t_dense_l[i];
        if !mono {
            grads.t_dense_r[i] += adj_s_cab[1] * rec.s_core_hist[i][1];
            adj_state.s_core_ring[idx][1] += adj_s_cab[1] * s1p.t_dense_r[i];
        }
    }
    let adj_s_core = if mono {
        [adj_s_cab[0] + adj_u_ap[0] + adj_sc_ring[0], 0.0]
    } else {
        [
            adj_s_cab[0] + adj_u_ap[0] + adj_sc_ring[0],
            adj_s_cab[1] + adj_u_ap[1] + adj_sc_ring[1],
        ]
    };

    // 5. Reverse u_1x PDC ring read & write
    let u_pos = rec.u_1x_pos;
    let pdc_idx = u_pos.wrapping_sub(s1p.pdc_samples) & U1X_RING_MASK;
    for ch in 0..num_ch {
        adj_state.u_1x_ring[pdc_idx][ch] += adj_u_pdc[ch];
    }
    let adj_u_1x = core::mem::take(&mut adj_state.u_1x_ring[u_pos]);
    (adj_s_core, adj_u_1x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_node2_cab_l_modal_and_sparse_er_central_fd() {
        let n = 80_usize;
        let sr = 48_000.0;
        let sc: Vec<[f64; 2]> = (0..n)
            .map(|t| [((t as f64) * 0.13).sin(), -0.8 * ((t as f64) * 0.19).cos()])
            .collect();
        let u1x: Vec<[f64; 2]> = (0..n)
            .map(|t| {
                [
                    0.5 * ((t as f64) * 0.09).cos(),
                    0.4 * ((t as f64) * 0.15).sin(),
                ]
            })
            .collect();
        let w_cab: Vec<[f64; 2]> = (0..n)
            .map(|t| [((t as f64) * 0.21).cos(), ((t as f64) * 0.11).sin()])
            .collect();
        let w_er: Vec<[f64; 2]> = (0..n)
            .map(|t| {
                [
                    0.7 * ((t as f64) * 0.17).sin(),
                    -0.6 * ((t as f64) * 0.29).cos(),
                ]
            })
            .collect();

        let mut td_l = [0.0_f64; NUM_T_DENSE_TAPS_ULTRA];
        let mut td_r = [0.0_f64; NUM_T_DENSE_TAPS_ULTRA];
        for i in 0..8 {
            td_l[i] = 0.05 * ((i as f64) + 1.0).sin();
            td_r[i] = -0.04 * ((i as f64) + 1.0).cos();
        }
        let mut modals = [LModalBiquadF64::neutral(); NUM_L_MODAL_BIQUADS_ULTRA];
        modals[0] = LModalBiquadF64 {
            log2_fc_hz: 8.5,
            k: 0.45,
            b_gamma: 1.0,
            w_lp_l: 0.25,
            w_lp_r: -0.2,
            w_bp_l: -0.15,
            w_bp_r: 0.3,
            ..LModalBiquadF64::neutral()
        };
        modals[1] = LModalBiquadF64 {
            log2_fc_hz: 10.2,
            k: 0.75,
            b_gamma: 0.85,
            w_lp_l: -0.1,
            w_lp_r: 0.15,
            w_bp_l: 0.22,
            w_bp_r: -0.18,
            ..LModalBiquadF64::neutral()
        };
        let mut ers = [SparseErTapF64::default(); NUM_SPARSE_ER_TAPS_ULTRA];
        ers[0] = SparseErTapF64 {
            delay_samples_48k: 12.35,
            gain_l: 0.3,
            gain_r: -0.25,
            damp_log2_fc_hz: 11.2,
        };
        let g_di = [0.4, -0.3];

        let run_obj = |tdl: &[f64; 128],
                       tdr: &[f64; 128],
                       ms: &[LModalBiquadF64; 32],
                       es: &[SparseErTapF64; 32],
                       gd: [f64; 2]|
         -> f64 {
            let rm: Vec<_> = ms[..4]
                .iter()
                .map(|b| ResolvedLModalF64::from_biquad(b, sr))
                .collect();
            let re: Vec<_> = es[..4]
                .iter()
                .map(|t| ResolvedSparseErTapF64::from_tap(t, sr))
                .collect();
            let p1 = Node2Step1Params {
                n_dense: 8,
                t_dense_l: tdl,
                t_dense_r: tdr,
                n_modal: 4,
                l_modal: &rm,
                g_di_lr: gd,
                pdc_samples: 16,
                mono_fast: false,
            };
            let mut st = Node2CabAndErStateF64::default();
            let mut acc = 0.0;
            for t in 0..n {
                let (cab, er, _) =
                    step_node2_cab_and_er_forward(&mut st, sc[t], u1x[t], &p1, &re, false);
                acc += cab[0] * w_cab[t][0]
                    + cab[1] * w_cab[t][1]
                    + er[0] * w_er[t][0]
                    + er[1] * w_er[t][1];
            }
            acc
        };

        let rm: Vec<_> = modals[..4]
            .iter()
            .map(|b| ResolvedLModalF64::from_biquad(b, sr))
            .collect();
        let re: Vec<_> = ers[..4]
            .iter()
            .map(|t| ResolvedSparseErTapF64::from_tap(t, sr))
            .collect();
        let p1 = Node2Step1Params {
            n_dense: 8,
            t_dense_l: &td_l,
            t_dense_r: &td_r,
            n_modal: 4,
            l_modal: &rm,
            g_di_lr: g_di,
            pdc_samples: 16,
            mono_fast: false,
        };
        let mut st = Node2CabAndErStateF64::default();
        let mut recs = Vec::with_capacity(n);
        for t in 0..n {
            let (_, _, r) = step_node2_cab_and_er_forward(&mut st, sc[t], u1x[t], &p1, &re, true);
            recs.push(r.unwrap());
        }
        let mut adj_st = Node2CabAndErStateF64::default();
        let mut g_di_g = [0.0; 2];
        let mut tdl_g = [0.0; 128];
        let mut tdr_g = [0.0; 128];
        let mut lm_g = [LModalBiquadGradsF64::default(); 32];
        let mut er_g = [SparseErTapGradsF64::default(); 32];
        for t in (0..n).rev() {
            let mut gm = Node2StepGradsMut {
                g_di_lr: &mut g_di_g,
                t_dense_l: &mut tdl_g,
                t_dense_r: &mut tdr_g,
                l_modal: &mut lm_g,
                t_sparse_er: &mut er_g,
            };
            let _ = step_node2_cab_and_er_reverse(
                &mut adj_st,
                &recs[t],
                w_cab[t],
                w_er[t],
                &p1,
                &re,
                &mut gm,
            );
        }

        let eps = 1.0e-7;
        let check = |name: &str, ana: f64, fd: f64| {
            let sc = ana.abs().max(fd.abs()).max(1.0e-3);
            assert!((ana - fd).abs() < 1.0e-6 * sc, "{name}: ana={ana} fd={fd}");
        };
        let fd_gdi0 = (run_obj(&td_l, &td_r, &modals, &ers, [g_di[0] + eps, g_di[1]])
            - run_obj(&td_l, &td_r, &modals, &ers, [g_di[0] - eps, g_di[1]]))
            / (2.0 * eps);
        check("g_di[0]", g_di_g[0], fd_gdi0);

        let mut mp = modals;
        let mut mm = modals;
        mp[0].log2_fc_hz += eps;
        mm[0].log2_fc_hz -= eps;
        check(
            "modal0.log2_fc",
            lm_g[0].log2_fc_hz,
            (run_obj(&td_l, &td_r, &mp, &ers, g_di) - run_obj(&td_l, &td_r, &mm, &ers, g_di))
                / (2.0 * eps),
        );
        let mut mp = modals;
        let mut mm = modals;
        mp[0].k += eps;
        mm[0].k -= eps;
        check(
            "modal0.k",
            lm_g[0].k,
            (run_obj(&td_l, &td_r, &mp, &ers, g_di) - run_obj(&td_l, &td_r, &mm, &ers, g_di))
                / (2.0 * eps),
        );
        let mut ep = ers;
        let mut em = ers;
        ep[0].delay_samples_48k += eps;
        em[0].delay_samples_48k -= eps;
        check(
            "er0.delay",
            er_g[0].delay_samples_48k,
            (run_obj(&td_l, &td_r, &modals, &ep, g_di) - run_obj(&td_l, &td_r, &modals, &em, g_di))
                / (2.0 * eps),
        );
        let mut ep = ers;
        let mut em = ers;
        ep[0].damp_log2_fc_hz += eps;
        em[0].damp_log2_fc_hz -= eps;
        check(
            "er0.damp_log2_fc",
            er_g[0].damp_log2_fc_hz,
            (run_obj(&td_l, &td_r, &modals, &ep, g_di) - run_obj(&td_l, &td_r, &modals, &em, g_di))
                / (2.0 * eps),
        );
    }
}
