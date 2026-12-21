//! Double-precision (`f64`) unified `1x` `T` continuous-lag Catmull-Rom + 1-pole damped
//! reflection bank (`[16, 32, 48, 64]` taps on post-strip `y_strips`, plus `u_pdc` dry-bypass
//! delay ring) forward evaluator and exact reverse-mode BPTT adjoint (`ADR-0030`,
//! `ref[dsp.op-t.ring.declaration]`, `ref[train.pipeline.isomorphism-parity]`).

mod column_filter;

use core::f64::consts::{LN_2, TAU};

use dnam_kernels::MAX_PARALRU_R_F32;

use crate::solver::model::{NUM_SPARSE_ER_TAPS_ULTRA, SparseErTapF64};

pub use column_filter::{
    ColumnReflFilterSpec, filter_column_by_hydrated_t_refl_f64,
    filter_column_by_hydrated_t_refl_pss_f64,
};

/// Power-of-two `u_1x` dry bypass ring capacity (`64 >= SONA_V5_MASTER_4X_PDC = 38`).
pub const U1X_RING_CAP: usize = 64;
/// Power-of-two `y_strips` reflection ring capacity (`32,768 = 4,096 * 8` up to `384 kHz`).
pub const Y_STRIPS_RING_CAP: usize = 32_768;

const U1X_RING_MASK: usize = U1X_RING_CAP - 1;
const Y_STRIPS_RING_MASK: usize = Y_STRIPS_RING_CAP - 1;
const T_REFL_MAX_DELAY_48K: f64 = 4_096.0;
const T_REFL_MAX_TAU_HOST: f64 = (Y_STRIPS_RING_CAP - 4) as f64;
const MIN_DAMP_LOG2_FC: f64 = core::f32::consts::LOG2_10 as f64;
const MAX_DAMP_LOG2_FC: f64 = 18.5;

const _: () = assert!(U1X_RING_CAP.is_power_of_two());
const _: () = assert!(Y_STRIPS_RING_CAP.is_power_of_two());

/// Exact parameter gradients for one continuous-lag `1x` `T` reflection tap.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SparseErTapGradsF64 {
    /// Gradient wrt `delay_samples_48k` via analytical Catmull-Rom cubic derivative `dw/d(tau)`.
    pub delay_samples_48k: f64,
    /// Gradient wrt `gain_l`.
    pub gain_l: f64,
    /// Gradient wrt `gain_r`.
    pub gain_r: f64,
    /// Gradient wrt `damp_log2_fc_hz` (`0.0` when damping is bypassed).
    pub damp_log2_fc_hz: f64,
}

/// Alias matching `TransportReflectionTapF64`.
pub type TransportReflectionTapGradsF64 = SparseErTapGradsF64;

impl SparseErTapGradsF64 {
    /// Accumulates `other` into `self`.
    pub fn add_assign(&mut self, other: &Self) {
        self.delay_samples_48k += other.delay_samples_48k;
        self.gain_l += other.gain_l;
        self.gain_r += other.gain_r;
        self.damp_log2_fc_hz += other.damp_log2_fc_hz;
    }
}

/// Stack-safe recursive state for `u_pdc` dry alignment and `[16..64]` `1x` `T` reflections.
#[derive(Clone, Debug, PartialEq)]
pub struct TReflStateF64 {
    /// Circular `1x` raw dry Left ring for PDC alignment (`G_di * u[n - pdc]`).
    pub u_1x_ring_l: [f64; U1X_RING_CAP],
    /// Circular `1x` raw dry Right ring for PDC alignment.
    pub u_1x_ring_r: [f64; U1X_RING_CAP],
    /// Current write cursor into `u_1x_ring_*`.
    pub u_1x_pos: usize,
    /// Heap-allocated `32,768`-frame post-strip `y_strips` Left ring.
    pub y_strips_ring_l: Vec<f64>,
    /// Heap-allocated `32,768`-frame post-strip `y_strips` Right ring.
    pub y_strips_ring_r: Vec<f64>,
    /// Current write cursor into `y_strips_ring_*`.
    pub y_strips_pos: usize,
    /// Per-tap Left 1-pole low-pass damping states (`[0..64]`).
    pub damp_state_l: [f64; NUM_SPARSE_ER_TAPS_ULTRA],
    /// Per-tap Right 1-pole low-pass damping states (`[0..64]`).
    pub damp_state_r: [f64; NUM_SPARSE_ER_TAPS_ULTRA],
}

impl Default for TReflStateF64 {
    fn default() -> Self {
        Self {
            u_1x_ring_l: [0.0; U1X_RING_CAP],
            u_1x_ring_r: [0.0; U1X_RING_CAP],
            u_1x_pos: 0,
            y_strips_ring_l: vec![0.0; Y_STRIPS_RING_CAP],
            y_strips_ring_r: vec![0.0; Y_STRIPS_RING_CAP],
            y_strips_pos: 0,
            damp_state_l: [0.0; NUM_SPARSE_ER_TAPS_ULTRA],
            damp_state_r: [0.0; NUM_SPARSE_ER_TAPS_ULTRA],
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(in crate::solver::eval) struct HydratedReflTapF64 {
    pub idx: usize,
    pub d_int: usize,
    pub w: [f64; 4],
    pub dw_dmu: [f64; 4],
    pub dtau_dd48: f64,
    pub gain_l: f64,
    pub gain_r: f64,
    pub damped: bool,
    pub p: f64,
    pub dp_dlog2: f64,
}

/// Pre-hydrated, zero-heap stack bank of active `[16..64]` `1x` `T` reflection taps for hot
/// frame and `VarPro` column loops (`0-ULP` identical to per-frame tap hydration).
#[derive(Clone, Copy, Debug)]
pub struct HydratedReflBankF64 {
    taps: [HydratedReflTapF64; NUM_SPARSE_ER_TAPS_ULTRA],
    len: usize,
}

impl HydratedReflBankF64 {
    /// Hydrates all active non-zero taps in `taps[..n_refl]` at `sample_rate_hz` onto the stack.
    #[must_use]
    pub fn hydrate(taps: &[SparseErTapF64], n_refl: usize, sample_rate_hz: f64) -> Self {
        let sr = if sample_rate_hz.is_finite() && sample_rate_hz > 0.0 {
            sample_rate_hz
        } else {
            48_000.0
        };
        let rate_scale = sr / 48_000.0;
        let max_p = f64::from(MAX_PARALRU_R_F32);
        let lim = n_refl.min(taps.len()).min(NUM_SPARSE_ER_TAPS_ULTRA);
        let mut out = [HydratedReflTapF64::default(); NUM_SPARSE_ER_TAPS_ULTRA];
        let mut len = 0_usize;

        for (idx, tap) in taps.iter().enumerate().take(lim) {
            if !tap.delay_samples_48k.is_finite()
                || tap.delay_samples_48k <= 0.0
                || (tap.gain_l == 0.0 && tap.gain_r == 0.0)
            {
                continue;
            }
            let d48_open =
                tap.delay_samples_48k > 1.0 && tap.delay_samples_48k < T_REFL_MAX_DELAY_48K;
            let d48 = tap.delay_samples_48k.clamp(1.0, T_REFL_MAX_DELAY_48K);
            let tau_raw = d48 * rate_scale;
            let tau_open = d48_open && tau_raw > 1.0 && tau_raw < T_REFL_MAX_TAU_HOST;
            let tau_host = tau_raw.clamp(1.0, T_REFL_MAX_TAU_HOST);
            let d_int = (tau_host.floor() as usize).max(1);
            let mu = tau_host - (d_int as f64);
            let mu2 = mu * mu;
            let mu3 = mu2 * mu;
            let w = [
                -0.5 * mu + mu2 - 0.5 * mu3,
                1.0 - 2.5 * mu2 + 1.5 * mu3,
                0.5 * mu + 2.0 * mu2 - 1.5 * mu3,
                -0.5 * mu2 + 0.5 * mu3,
            ];
            let dw_dmu = [
                -0.5 + 2.0 * mu - 1.5 * mu2,
                -5.0 * mu + 4.5 * mu2,
                0.5 + 4.0 * mu - 4.5 * mu2,
                -mu + 1.5 * mu2,
            ];
            let dtau_dd48 = if tau_open { rate_scale } else { 0.0 };

            let (damped, p, dp_dlog2) =
                if tap.damp_log2_fc_hz.is_finite() && tap.damp_log2_fc_hz > 0.0 {
                    let log2_open = tap.damp_log2_fc_hz > MIN_DAMP_LOG2_FC
                        && tap.damp_log2_fc_hz < MAX_DAMP_LOG2_FC;
                    let log2_fc = tap
                        .damp_log2_fc_hz
                        .clamp(MIN_DAMP_LOG2_FC, MAX_DAMP_LOG2_FC);
                    let fc_hz = 2.0_f64.powf(log2_fc);
                    let arg = -TAU * fc_hz / sr;
                    let p_raw = arg.exp();
                    let p_clamped = p_raw.clamp(0.0, max_p);
                    let dp = if log2_open && p_raw > 0.0 && p_raw < max_p {
                        p_raw * arg * LN_2
                    } else {
                        0.0
                    };
                    (true, p_clamped, dp)
                } else {
                    (false, 0.0, 0.0)
                };

            out[len] = HydratedReflTapF64 {
                idx,
                d_int,
                w,
                dw_dmu,
                dtau_dd48,
                gain_l: tap.gain_l,
                gain_r: tap.gain_r,
                damped,
                p,
                dp_dlog2,
            };
            len += 1;
        }
        Self { taps: out, len }
    }

    /// Returns `true` when zero active non-zero reflection taps are present.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(in crate::solver::eval) fn as_slice(&self) -> &[HydratedReflTapF64] {
        &self.taps[..self.len]
    }
}

/// Steps one `1x` host frame through `u_pdc` dry alignment and a pre-hydrated [`HydratedReflBankF64`],
/// avoiding per-frame heap allocation and `exp`/`powf` transcendentals (`0-ULP` identical).
#[inline]
pub fn step_t_refl_hydrated_forward_f64(
    bank: &HydratedReflBankF64,
    u_1x_lr: [f64; 2],
    pdc_samples: usize,
    y_strips_lr: [f64; 2],
    state: &mut TReflStateF64,
) -> ([f64; 2], [f64; 2]) {
    let u_pos = state.u_1x_pos & U1X_RING_MASK;
    state.u_1x_ring_l[u_pos] = u_1x_lr[0];
    state.u_1x_ring_r[u_pos] = u_1x_lr[1];
    let pdc_c = pdc_samples.min(U1X_RING_CAP - 1);
    let r_pos = (u_pos + U1X_RING_CAP - pdc_c) & U1X_RING_MASK;
    let u_pdc_lr = [state.u_1x_ring_l[r_pos], state.u_1x_ring_r[r_pos]];
    state.u_1x_pos = (u_pos + 1) & U1X_RING_MASK;

    let pos = state.y_strips_pos & Y_STRIPS_RING_MASK;
    state.y_strips_ring_l[pos] = y_strips_lr[0];
    state.y_strips_ring_r[pos] = y_strips_lr[1];

    let mut refl_acc = [0.0_f64; 2];
    for ht in bank.as_slice() {
        let i_m1 = (pos + Y_STRIPS_RING_CAP - (ht.d_int - 1)) & Y_STRIPS_RING_MASK;
        let i_0 = (pos + Y_STRIPS_RING_CAP - ht.d_int) & Y_STRIPS_RING_MASK;
        let i_1 = (pos + Y_STRIPS_RING_CAP - (ht.d_int + 1)) & Y_STRIPS_RING_MASK;
        let i_2 = (pos + Y_STRIPS_RING_CAP - (ht.d_int + 2)) & Y_STRIPS_RING_MASK;

        let raw_l = ht.w[0] * state.y_strips_ring_l[i_m1]
            + ht.w[1] * state.y_strips_ring_l[i_0]
            + ht.w[2] * state.y_strips_ring_l[i_1]
            + ht.w[3] * state.y_strips_ring_l[i_2];
        let raw_r = ht.w[0] * state.y_strips_ring_r[i_m1]
            + ht.w[1] * state.y_strips_ring_r[i_0]
            + ht.w[2] * state.y_strips_ring_r[i_1]
            + ht.w[3] * state.y_strips_ring_r[i_2];

        let (yl, yr) = if ht.damped {
            let one_m_p = 1.0 - ht.p;
            let nl = one_m_p * raw_l + ht.p * state.damp_state_l[ht.idx];
            let nr = one_m_p * raw_r + ht.p * state.damp_state_r[ht.idx];
            state.damp_state_l[ht.idx] = nl;
            state.damp_state_r[ht.idx] = nr;
            (nl, nr)
        } else {
            (raw_l, raw_r)
        };
        refl_acc[0] += ht.gain_l * yl;
        refl_acc[1] += ht.gain_r * yr;
    }
    state.y_strips_pos = (pos + 1) & Y_STRIPS_RING_MASK;
    (u_pdc_lr, refl_acc)
}

/// Steps one `1x` host frame through `u_pdc` dry alignment and `[16..64]` `1x` `T` reflections,
/// returning `(u_pdc_lr, refl_acc_lr)` (`0-ULP` parity with `dnam_vm::graph::t_reflections`).
#[inline]
pub fn step_t_refl_forward_f64(
    taps: &[SparseErTapF64],
    n_refl: usize,
    sample_rate_hz: f64,
    u_1x_lr: [f64; 2],
    pdc_samples: usize,
    y_strips_lr: [f64; 2],
    state: &mut TReflStateF64,
) -> ([f64; 2], [f64; 2]) {
    let bank = HydratedReflBankF64::hydrate(taps, n_refl, sample_rate_hz);
    step_t_refl_hydrated_forward_f64(&bank, u_1x_lr, pdc_samples, y_strips_lr, state)
}

/// Chunk-level snapshot before stepping `chunk_len` frames through `TReflStateF64`, enabling
/// exact `O(active_taps * chunk_len)` reverse-mode BPTT with minimal memory footprint.
#[derive(Clone, Debug)]
pub struct TReflChunkTapeF64 {
    n_refl: usize,
    sample_rate_hz: f64,
    hist_len: usize,
    ext_y_l: Vec<f64>,
    ext_y_r: Vec<f64>,
    init_damp_l: [f64; NUM_SPARSE_ER_TAPS_ULTRA],
    init_damp_r: [f64; NUM_SPARSE_ER_TAPS_ULTRA],
}

impl TReflChunkTapeF64 {
    /// Captures the pre-chunk history needed by `taps[0..n_refl]` from `state` before a chunk of
    /// `chunk_len` frames begins.
    #[must_use]
    pub fn begin_chunk(
        taps: &[SparseErTapF64],
        n_refl: usize,
        sample_rate_hz: f64,
        state: &TReflStateF64,
        chunk_len: usize,
    ) -> Self {
        let bank = HydratedReflBankF64::hydrate(taps, n_refl, sample_rate_hz);
        let max_d_int = bank.as_slice().iter().map(|t| t.d_int).max().unwrap_or(0);
        let hist_len = if max_d_int == 0 {
            0
        } else {
            (max_d_int + 2).min(Y_STRIPS_RING_CAP)
        };
        let mut ext_y_l = Vec::with_capacity(hist_len + chunk_len);
        let mut ext_y_r = Vec::with_capacity(hist_len + chunk_len);
        let pos0 = state.y_strips_pos & Y_STRIPS_RING_MASK;
        for h in (1..=hist_len).rev() {
            let r_idx = (pos0 + Y_STRIPS_RING_CAP - h) & Y_STRIPS_RING_MASK;
            ext_y_l.push(state.y_strips_ring_l[r_idx]);
            ext_y_r.push(state.y_strips_ring_r[r_idx]);
        }
        Self {
            n_refl,
            sample_rate_hz,
            hist_len,
            ext_y_l,
            ext_y_r,
            init_damp_l: state.damp_state_l,
            init_damp_r: state.damp_state_r,
        }
    }

    /// Appends one frame's `y_strips` output during the forward chunk pass.
    #[inline]
    pub fn push_frame(&mut self, y_strips_lr: [f64; 2]) {
        self.ext_y_l.push(y_strips_lr[0]);
        self.ext_y_r.push(y_strips_lr[1]);
    }
}

/// Persistent reverse-carry state across chunk boundaries for `1x` `T` reflections and `u_pdc`.
#[derive(Clone, Debug)]
pub struct TReflReverseCarryF64 {
    /// Future-chunk adjoint contributions to `u_1x` delayed by up to `U1X_RING_CAP - 1`.
    pub adj_u_1x_tail: [[f64; 2]; U1X_RING_CAP],
    /// Future-chunk adjoint contributions to `y_strips` delayed by up to `Y_STRIPS_RING_CAP`.
    pub adj_y_strips_tail_l: Vec<f64>,
    /// Future-chunk adjoint contributions to `y_strips` Right.
    pub adj_y_strips_tail_r: Vec<f64>,
    /// Per-tap Left 1-pole damping reverse state across chunks.
    pub adj_damp_l: [f64; NUM_SPARSE_ER_TAPS_ULTRA],
    /// Per-tap Right 1-pole damping reverse state across chunks.
    pub adj_damp_r: [f64; NUM_SPARSE_ER_TAPS_ULTRA],
}

impl Default for TReflReverseCarryF64 {
    fn default() -> Self {
        Self {
            adj_u_1x_tail: [[0.0; 2]; U1X_RING_CAP],
            adj_y_strips_tail_l: vec![0.0; Y_STRIPS_RING_CAP],
            adj_y_strips_tail_r: vec![0.0; Y_STRIPS_RING_CAP],
            adj_damp_l: [0.0; NUM_SPARSE_ER_TAPS_ULTRA],
            adj_damp_r: [0.0; NUM_SPARSE_ER_TAPS_ULTRA],
        }
    }
}

/// Pulls back `adj_refl_chunk` (`[L, R]` per frame of the chunk) across all active `[16..64]`
/// `1x` `T` reflection taps, accumulating exact tap parameter gradients into `tap_grads` and
/// adding exact `y_strips` reflection pullbacks into `adj_y_strips_chunk` (`[L, R]` per frame,
/// updating `carry` for cross-chunk lag and damping continuity).
pub fn pullback_t_refl_chunk_f64(
    taps: &[SparseErTapF64],
    tape: &TReflChunkTapeF64,
    adj_refl_chunk: &[[f64; 2]],
    adj_y_strips_chunk: &mut [[f64; 2]],
    carry: &mut TReflReverseCarryF64,
    tap_grads: &mut [SparseErTapGradsF64; NUM_SPARSE_ER_TAPS_ULTRA],
) {
    let chunk_len = adj_refl_chunk.len().min(adj_y_strips_chunk.len());
    if chunk_len == 0 {
        return;
    }
    // Seed adj_y_ext from carry's future-chunk tail, then shift any remaining tail (> chunk_len).
    let total_len = tape.hist_len + chunk_len;
    let mut adj_ext_l = vec![0.0_f64; total_len];
    let mut adj_ext_r = vec![0.0_f64; total_len];
    for i in 0..chunk_len {
        let from_future_idx = chunk_len - 1 - i;
        if from_future_idx < carry.adj_y_strips_tail_l.len() {
            adj_ext_l[tape.hist_len + i] += carry.adj_y_strips_tail_l[from_future_idx];
            adj_ext_r[tape.hist_len + i] += carry.adj_y_strips_tail_r[from_future_idx];
        }
    }
    // Shift future tail beyond this chunk by `chunk_len` into `hist_len` or remaining tail.
    let mut next_tail_l = vec![0.0_f64; Y_STRIPS_RING_CAP];
    let mut next_tail_r = vec![0.0_f64; Y_STRIPS_RING_CAP];
    for k in chunk_len..Y_STRIPS_RING_CAP {
        let rem = k - chunk_len;
        next_tail_l[rem] = carry.adj_y_strips_tail_l[k];
        next_tail_r[rem] = carry.adj_y_strips_tail_r[k];
    }

    let bank = HydratedReflBankF64::hydrate(taps, tape.n_refl, tape.sample_rate_hz);
    let active = bank.as_slice();
    let any_damped = active.iter().any(|t| t.damped);
    let mut raw_l_buf = if any_damped {
        vec![0.0_f64; chunk_len]
    } else {
        Vec::new()
    };
    let mut raw_r_buf = if any_damped {
        vec![0.0_f64; chunk_len]
    } else {
        Vec::new()
    };
    let mut damp_hist_l = if any_damped {
        vec![0.0_f64; chunk_len + 1]
    } else {
        Vec::new()
    };
    let mut damp_hist_r = if any_damped {
        vec![0.0_f64; chunk_len + 1]
    } else {
        Vec::new()
    };

    for ht in active {
        let tg = &mut tap_grads[ht.idx];
        if ht.damped {
            let one_m_p = 1.0 - ht.p;
            damp_hist_l[0] = tape.init_damp_l[ht.idx];
            damp_hist_r[0] = tape.init_damp_r[ht.idx];
            for n in 0..chunk_len {
                let base = tape.hist_len + n;
                let rl = ht.w[0] * tape.ext_y_l[base - (ht.d_int - 1)]
                    + ht.w[1] * tape.ext_y_l[base - ht.d_int]
                    + ht.w[2] * tape.ext_y_l[base - (ht.d_int + 1)]
                    + ht.w[3] * tape.ext_y_l[base - (ht.d_int + 2)];
                let rr = ht.w[0] * tape.ext_y_r[base - (ht.d_int - 1)]
                    + ht.w[1] * tape.ext_y_r[base - ht.d_int]
                    + ht.w[2] * tape.ext_y_r[base - (ht.d_int + 1)]
                    + ht.w[3] * tape.ext_y_r[base - (ht.d_int + 2)];
                raw_l_buf[n] = rl;
                raw_r_buf[n] = rr;
                damp_hist_l[n + 1] = one_m_p * rl + ht.p * damp_hist_l[n];
                damp_hist_r[n + 1] = one_m_p * rr + ht.p * damp_hist_r[n];
            }

            let mut adj_dl = carry.adj_damp_l[ht.idx];
            let mut adj_dr = carry.adj_damp_r[ht.idx];
            for n in (0..chunk_len).rev() {
                let ar = adj_refl_chunk[n];
                tg.gain_l += ar[0] * damp_hist_l[n + 1];
                tg.gain_r += ar[1] * damp_hist_r[n + 1];
                let ayl = ar[0] * ht.gain_l + ht.p * adj_dl;
                let ayr = ar[1] * ht.gain_r + ht.p * adj_dr;
                adj_dl = ayl;
                adj_dr = ayr;
                tg.damp_log2_fc_hz += (ayl * (damp_hist_l[n] - raw_l_buf[n])
                    + ayr * (damp_hist_r[n] - raw_r_buf[n]))
                    * ht.dp_dlog2;
                let araw_l = ayl * one_m_p;
                let araw_r = ayr * one_m_p;
                pullback_catmull_rom_tap(
                    ht,
                    tape,
                    tape.hist_len + n,
                    [araw_l, araw_r],
                    &mut adj_ext_l,
                    &mut adj_ext_r,
                    &mut tg.delay_samples_48k,
                );
            }
            carry.adj_damp_l[ht.idx] = adj_dl;
            carry.adj_damp_r[ht.idx] = adj_dr;
        } else {
            for n in (0..chunk_len).rev() {
                let ar = adj_refl_chunk[n];
                let base = tape.hist_len + n;
                let rl = ht.w[0] * tape.ext_y_l[base - (ht.d_int - 1)]
                    + ht.w[1] * tape.ext_y_l[base - ht.d_int]
                    + ht.w[2] * tape.ext_y_l[base - (ht.d_int + 1)]
                    + ht.w[3] * tape.ext_y_l[base - (ht.d_int + 2)];
                let rr = ht.w[0] * tape.ext_y_r[base - (ht.d_int - 1)]
                    + ht.w[1] * tape.ext_y_r[base - ht.d_int]
                    + ht.w[2] * tape.ext_y_r[base - (ht.d_int + 1)]
                    + ht.w[3] * tape.ext_y_r[base - (ht.d_int + 2)];
                tg.gain_l += ar[0] * rl;
                tg.gain_r += ar[1] * rr;
                let araw_l = ar[0] * ht.gain_l;
                let araw_r = ar[1] * ht.gain_r;
                pullback_catmull_rom_tap(
                    ht,
                    tape,
                    base,
                    [araw_l, araw_r],
                    &mut adj_ext_l,
                    &mut adj_ext_r,
                    &mut tg.delay_samples_48k,
                );
            }
        }
    }

    for i in 0..chunk_len {
        adj_y_strips_chunk[i][0] += adj_ext_l[tape.hist_len + i];
        adj_y_strips_chunk[i][1] += adj_ext_r[tape.hist_len + i];
    }
    for h in 1..=tape.hist_len {
        let ext_idx = tape.hist_len - h;
        if h - 1 < Y_STRIPS_RING_CAP {
            next_tail_l[h - 1] += adj_ext_l[ext_idx];
            next_tail_r[h - 1] += adj_ext_r[ext_idx];
        }
    }
    carry.adj_y_strips_tail_l = next_tail_l;
    carry.adj_y_strips_tail_r = next_tail_r;
}

#[inline(always)]
fn pullback_catmull_rom_tap(
    ht: &HydratedReflTapF64,
    tape: &TReflChunkTapeF64,
    base: usize,
    araw_lr: [f64; 2],
    adj_ext_l: &mut [f64],
    adj_ext_r: &mut [f64],
    grad_delay_48k: &mut f64,
) {
    let [araw_l, araw_r] = araw_lr;
    let i0 = base - (ht.d_int - 1);
    let i1 = base - ht.d_int;
    let i2 = base - (ht.d_int + 1);
    let i3 = base - (ht.d_int + 2);
    adj_ext_l[i0] += araw_l * ht.w[0];
    adj_ext_l[i1] += araw_l * ht.w[1];
    adj_ext_l[i2] += araw_l * ht.w[2];
    adj_ext_l[i3] += araw_l * ht.w[3];
    adj_ext_r[i0] += araw_r * ht.w[0];
    adj_ext_r[i1] += araw_r * ht.w[1];
    adj_ext_r[i2] += araw_r * ht.w[2];
    adj_ext_r[i3] += araw_r * ht.w[3];
    if ht.dtau_dd48 != 0.0 {
        let draw_l = ht.dw_dmu[0] * tape.ext_y_l[i0]
            + ht.dw_dmu[1] * tape.ext_y_l[i1]
            + ht.dw_dmu[2] * tape.ext_y_l[i2]
            + ht.dw_dmu[3] * tape.ext_y_l[i3];
        let draw_r = ht.dw_dmu[0] * tape.ext_y_r[i0]
            + ht.dw_dmu[1] * tape.ext_y_r[i1]
            + ht.dw_dmu[2] * tape.ext_y_r[i2]
            + ht.dw_dmu[3] * tape.ext_y_r[i3];
        *grad_delay_48k += (araw_l * draw_l + araw_r * draw_r) * ht.dtau_dd48;
    }
}

/// Pulls back `adj_u_pdc` (delayed by `pdc_samples`) into `adj_u_1x` for one frame in reverse order.
#[inline]
pub fn pullback_u_pdc_frame_rev(
    adj_u_pdc: [f64; 2],
    pdc_samples: usize,
    carry: &mut TReflReverseCarryF64,
) -> [f64; 2] {
    let pdc_c = pdc_samples.min(U1X_RING_CAP - 1);
    let mut cur = carry.adj_u_1x_tail[0];
    for k in 0..(U1X_RING_CAP - 1) {
        carry.adj_u_1x_tail[k] = carry.adj_u_1x_tail[k + 1];
    }
    carry.adj_u_1x_tail[U1X_RING_CAP - 1] = [0.0, 0.0];
    if pdc_c == 0 {
        cur[0] += adj_u_pdc[0];
        cur[1] += adj_u_pdc[1];
    } else {
        carry.adj_u_1x_tail[pdc_c - 1][0] += adj_u_pdc[0];
        carry.adj_u_1x_tail[pdc_c - 1][1] += adj_u_pdc[1];
    }
    cur
}

#[cfg(test)]
mod tests {
    use dnam_vm::bin::TransportReflectionBank16Wire;
    use dnam_vm::graph::t_reflections::{
        T_REFL_INLINE_RING_CAP, TransportReflBank16Hot, TransportReflDampState,
    };
    use dnam_vm::math::{f32_to_fp16, fp16_to_f32};
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::F32;

    use super::*;

    #[test]
    fn test_t_refl_vm_parity_multi_chunk_continuity_and_central_fd() {
        let sr = 48_000.0;
        let mut taps = [SparseErTapF64::default(); NUM_SPARSE_ER_TAPS_ULTRA];
        taps[0] = SparseErTapF64 {
            delay_samples_48k: 1.375, // exercises sub-2-sample Catmull-Rom s_m1 instantaneous weight!
            gain_l: f64::from(fp16_to_f32(f32_to_fp16(0.28))),
            gain_r: f64::from(fp16_to_f32(f32_to_fp16(-0.19))),
            damp_log2_fc_hz: 0.0,
        };
        taps[1] = SparseErTapF64 {
            delay_samples_48k: 17.625,
            gain_l: f64::from(fp16_to_f32(f32_to_fp16(-0.22))),
            gain_r: f64::from(fp16_to_f32(f32_to_fp16(0.31))),
            damp_log2_fc_hz: f64::from(fp16_to_f32(f32_to_fp16(11.25))),
        };
        taps[2] = SparseErTapF64 {
            delay_samples_48k: 63.25,
            gain_l: f64::from(fp16_to_f32(f32_to_fp16(0.16))),
            gain_r: f64::from(fp16_to_f32(f32_to_fp16(0.14))),
            damp_log2_fc_hz: f64::from(fp16_to_f32(f32_to_fp16(12.5))),
        };

        let mut wire_bank = TransportReflectionBank16Wire::new_zeroed();
        for i in 0..3 {
            wire_bank.delay_samples_48k[i] = F32::new(taps[i].delay_samples_48k as f32);
            wire_bank.damp_log2_fc_hz[i] = F32::new(taps[i].damp_log2_fc_hz as f32);
            wire_bank.gain_l_f32[i] = F32::new(taps[i].gain_l as f32);
            wire_bank.gain_r_f32[i] = F32::new(taps[i].gain_r as f32);
        }
        let vm_bank = TransportReflBank16Hot::from_wire(&wire_bank, sr, T_REFL_INLINE_RING_CAP);
        for i in 1..=2 {
            let p_vm = f64::from(fp16_to_f32(vm_bank.damp_pole_fp16[i]));
            taps[i].damp_log2_fc_hz = (-p_vm.ln() * sr / TAU).log2();
        }
        let mut vm_damp = TransportReflDampState::default();
        let mut vm_ring_l = [0.0_f32; T_REFL_INLINE_RING_CAP];
        let mut vm_ring_r = [0.0_f32; T_REFL_INLINE_RING_CAP];
        let mut vm_pos = 0_usize;

        let n = 160;
        let y_l: Vec<f64> = (0..n)
            .map(|i| 0.45 * (TAU * 290.0 * (i as f64) / sr).sin() + 0.2 * ((i as f64) * 0.37).cos())
            .collect();
        let y_r: Vec<f64> = (0..n)
            .map(|i| {
                0.38 * (TAU * 510.0 * (i as f64) / sr).cos() - 0.15 * ((i as f64) * 0.29).sin()
            })
            .collect();
        let adj_l: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.19 + 0.4).sin()).collect();
        let adj_r: Vec<f64> = (0..n).map(|i| -((i as f64) * 0.23 + 0.2).cos()).collect();

        // Step across 3 chunks (50 + 55 + 55) to verify multi-chunk BPTT carry continuity!
        let mut st = TReflStateF64::default();
        let chunk_bounds = [(0_usize, 50_usize), (50, 105), (105, 160)];
        let mut tapes = Vec::new();
        for &(s, e) in &chunk_bounds {
            let mut ct = TReflChunkTapeF64::begin_chunk(&taps, 16, sr, &st, e - s);
            for i in s..e {
                ct.push_frame([y_l[i], y_r[i]]);
                let (_, refl) = step_t_refl_forward_f64(
                    &taps,
                    16,
                    sr,
                    [y_l[i], y_r[i]],
                    20,
                    [y_l[i], y_r[i]],
                    &mut st,
                );
                vm_ring_l[vm_pos] = y_l[i] as f32;
                vm_ring_r[vm_pos] = y_r[i] as f32;
                let acc_vm = vm_bank.step_stereo(
                    &mut vm_damp,
                    &vm_ring_l,
                    &vm_ring_r,
                    vm_pos,
                    T_REFL_INLINE_RING_CAP - 1,
                );
                vm_pos = (vm_pos + 1) & (T_REFL_INLINE_RING_CAP - 1);
                assert!((refl[0] - f64::from(acc_vm[0])).abs() < 5.0e-6);
                assert!((refl[1] - f64::from(acc_vm[1])).abs() < 5.0e-6);
            }
            tapes.push(ct);
        }

        let mut carry = TReflReverseCarryF64::default();
        let mut grads = [SparseErTapGradsF64::default(); NUM_SPARSE_ER_TAPS_ULTRA];
        let mut adj_y = vec![[0.0_f64; 2]; n];
        for (c_idx, &(s, e)) in chunk_bounds.iter().enumerate().rev() {
            let adj_refl_slice: Vec<[f64; 2]> = (s..e).map(|i| [adj_l[i], adj_r[i]]).collect();
            pullback_t_refl_chunk_f64(
                &taps,
                &tapes[c_idx],
                &adj_refl_slice,
                &mut adj_y[s..e],
                &mut carry,
                &mut grads,
            );
        }

        let eval_loss = |cand_taps: &[SparseErTapF64; NUM_SPARSE_ER_TAPS_ULTRA],
                         yl: &[f64],
                         yr: &[f64]|
         -> f64 {
            let mut cst = TReflStateF64::default();
            let mut acc = 0.0;
            for i in 0..n {
                let (_, r) = step_t_refl_forward_f64(
                    cand_taps,
                    16,
                    sr,
                    [0.0, 0.0],
                    20,
                    [yl[i], yr[i]],
                    &mut cst,
                );
                acc += r[0] * adj_l[i] + r[1] * adj_r[i];
            }
            acc
        };

        let eps = 1.0e-6;
        for idx in 0..3 {
            let (mut tp, mut tm) = (taps, taps);
            tp[idx].delay_samples_48k += eps;
            tm[idx].delay_samples_48k -= eps;
            let fd_d = (eval_loss(&tp, &y_l, &y_r) - eval_loss(&tm, &y_l, &y_r)) / (2.0 * eps);
            let rel_d = (grads[idx].delay_samples_48k - fd_d).abs() / fd_d.abs().max(1.0e-7);
            assert!(rel_d < 1.0e-6, "tap {idx} delay FD rel={rel_d}");

            let (mut tp, mut tm) = (taps, taps);
            tp[idx].gain_l += eps;
            tm[idx].gain_l -= eps;
            let fd_gl = (eval_loss(&tp, &y_l, &y_r) - eval_loss(&tm, &y_l, &y_r)) / (2.0 * eps);
            let rel_gl = (grads[idx].gain_l - fd_gl).abs() / fd_gl.abs().max(1.0e-7);
            assert!(rel_gl < 1.0e-6, "tap {idx} gain_l FD rel={rel_gl}");

            if taps[idx].damp_log2_fc_hz > 0.0 {
                let (mut tp, mut tm) = (taps, taps);
                tp[idx].damp_log2_fc_hz += eps;
                tm[idx].damp_log2_fc_hz -= eps;
                let fd_p = (eval_loss(&tp, &y_l, &y_r) - eval_loss(&tm, &y_l, &y_r)) / (2.0 * eps);
                let rel_p = (grads[idx].damp_log2_fc_hz - fd_p).abs() / fd_p.abs().max(1.0e-7);
                assert!(rel_p < 1.0e-6, "tap {idx} damp FD rel={rel_p}");
            }
        }
        for i in [4_usize, 49, 50, 104, 105, 140] {
            let (mut ylp, mut ylm) = (y_l.clone(), y_l.clone());
            ylp[i] += eps;
            ylm[i] -= eps;
            let fd_y = (eval_loss(&taps, &ylp, &y_r) - eval_loss(&taps, &ylm, &y_r)) / (2.0 * eps);
            let rel_y = (adj_y[i][0] - fd_y).abs() / fd_y.abs().max(1.0e-7);
            assert!(rel_y < 1.0e-6, "adj_y[{i}][0] FD rel={rel_y}");
        }
    }
}
