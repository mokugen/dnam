//! Exact `1x`-host-rate `SONA v5.0` linear-readout basis extraction (`Phi`, pre-downsample
//! `HB31_LIVE` linear projection) and `Node 2` acoustic column filtering (`Psi = H_ac * Phi`)
//! sharing the canonical `[26, 50, 98, 194 <= 256]` nested block layout across `VarPro`,
//! Block-Triangular `STAT`, and Constructive Strip Boosting (`ADR-0030`,
//! `ref[train.pipeline.nested-varpro-schur]`).

use dnam_kernels::{
    ER_SPARSE_RING_CAP, ER_SPARSE_RING_MASK, OS_RATE_THRESH_192K_352K8_HZ,
    SONA_V5_FEATURES_PER_STRIP, decim47_live_table_index, os_rate_bracket_from_sr_hz,
    sharp3_table_index,
};
use dnam_vm::Tier;
use dnam_vm::bin::{DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT, DNBN_FLAG_WET_POLARITY_INV};

use crate::error::TrainError;
use crate::solver::eval::SonaV5EvalConfig;
use crate::solver::eval::hb31::{
    CORE_PDC_BYPASS_1X, CORE_PDC_LIVE_2X, Hb31DownStateF64, Hb31UpStateF64, Node1BridgeParamsF64,
    Node1BridgeStateF64, Sharp3StateF64,
};
use crate::solver::eval::node2_bptt::{
    Node2CabAndErStateF64, Node2Step1Params, ResolvedLModalF64, ResolvedSparseErTapF64,
    step_node2_cab_and_er_forward,
};
use crate::solver::eval::pooled_p_bptt::{PooledPParamsF64, PooledPStateF64};
use crate::solver::eval::strip_bptt::{StripStateF64, StripStepTapeF64, step_strip_forward_f64};
use crate::solver::model::SonaV5ModelF64;
use crate::solver::pooled::op_n_pre::OpNPreResolved;

/// Canonical nested `STAT` / `VarPro` block widths `[Lite, Full, Pro, Ultra]` (`sum = 194 <= 256`).
///
/// - Block 0 (`Lite`): `24` (`Strip 0`) + `2` (`G_di` + reserved stereo cross slot) = `26`
/// - Block 1 (`Full`): `24` (`Strip 1`) -> cumulative `50`
/// - Block 2 (`Pro`): `48` (`Strips 2..4`) -> cumulative `98`
/// - Block 3 (`Ultra`): `96` (`Strips 4..8`) -> cumulative `194 <= 256`
pub const SONA_V5_TIER_BLOCK_DIMS: [usize; 4] = [26, 24, 48, 96];

/// Cumulative active basis dimensions `[26, 50, 98, 194]` across `[Lite, Full, Pro, Ultra]`.
pub const SONA_V5_TIER_CUMULATIVE_DIMS: [usize; 4] = [26, 50, 98, 194];

/// Column index of `G_di` (`u_1x[n - PDC]`) inside Block 0 (`Lite`).
pub const SONA_V5_G_DI_COL: usize = SONA_V5_FEATURES_PER_STRIP;

/// Reserved auxiliary column inside Block 0 (`25`, keeping Block 0 width `= 26`).
pub const SONA_V5_AUX_COL: usize = SONA_V5_FEATURES_PER_STRIP + 1;

const _: () = assert!(SONA_V5_TIER_BLOCK_DIMS[0] == 26);
const _: () = assert!(
    SONA_V5_TIER_BLOCK_DIMS[0]
        + SONA_V5_TIER_BLOCK_DIMS[1]
        + SONA_V5_TIER_BLOCK_DIMS[2]
        + SONA_V5_TIER_BLOCK_DIMS[3]
        == 194
);
const _: () = assert!(SONA_V5_TIER_CUMULATIVE_DIMS[3] <= 256);

/// Returns the starting column index in the canonical `[26, 50, 98, 194]` layout for strip `s`.
#[inline]
#[must_use]
pub const fn strip_basis_col_offset(strip_idx: usize) -> usize {
    if strip_idx == 0 {
        0
    } else {
        SONA_V5_TIER_BLOCK_DIMS[0] + (strip_idx - 1) * SONA_V5_FEATURES_PER_STRIP
    }
}

/// Returns the cumulative basis dimension `[26, 50, 98, 194]` for `tier`.
#[inline]
#[must_use]
pub const fn tier_basis_dim(tier: Tier) -> usize {
    match tier {
        Tier::Lite => SONA_V5_TIER_CUMULATIVE_DIMS[0],
        Tier::Full => SONA_V5_TIER_CUMULATIVE_DIMS[1],
        Tier::Pro => SONA_V5_TIER_CUMULATIVE_DIMS[2],
        Tier::Ultra => SONA_V5_TIER_CUMULATIVE_DIMS[3],
    }
}

/// Extracted `1x`-host-rate linear-readout basis matrix (column-major `[col * num_frames + n]`).
#[derive(Clone, Debug)]
pub struct SonaV5BasisMatrix {
    /// Active basis column count (`[26, 50, 98, 194]`).
    pub dim: usize,
    /// Number of host `1x` frames `N`.
    pub num_frames: usize,
    /// Active tier used for extraction.
    pub tier: Tier,
    /// `true` when extracted via the `1 -> 1` 4-lane mono path (`cols_r == cols_l`).
    pub mono_4lane: bool,
    /// Left channel columns `[col * num_frames + n]`.
    pub cols_l: Vec<f64>,
    /// Right channel columns `[col * num_frames + n]`.
    pub cols_r: Vec<f64>,
}

impl SonaV5BasisMatrix {
    /// Returns immutable slice for Left column `col`.
    #[inline]
    #[must_use]
    pub fn col_l(&self, col: usize) -> &[f64] {
        &self.cols_l[col * self.num_frames..(col + 1) * self.num_frames]
    }

    /// Returns immutable slice for Right column `col`.
    #[inline]
    #[must_use]
    pub fn col_r(&self, col: usize) -> &[f64] {
        &self.cols_r[col * self.num_frames..(col + 1) * self.num_frames]
    }

    /// Contracts `model`'s current `[w_ro_lr, g_di_lr]` weights against this basis (`sum_c w[c] * col[c]`).
    #[must_use]
    pub fn contract_model_readout(&self, model: &SonaV5ModelF64) -> (Vec<f64>, Vec<f64>) {
        let (wl, wr) = pack_model_readout_weights(model, self.tier);
        self.contract_weights(&wl, &wr)
    }

    /// Contracts explicit Left/Right weight vectors `[dim]` against this basis.
    #[must_use]
    pub fn contract_weights(&self, w_l: &[f64], w_r: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = self.num_frames;
        let d = self.dim.min(w_l.len()).min(w_r.len());
        let mut out_l = vec![0.0_f64; n];
        let mut out_r = vec![0.0_f64; n];
        for c in 0..d {
            let g_l = w_l[c];
            let g_r = w_r[c];
            if g_l != 0.0 {
                let col = self.col_l(c);
                for i in 0..n {
                    out_l[i] += g_l * col[i];
                }
            }
            if g_r != 0.0 {
                let col = self.col_r(c);
                for i in 0..n {
                    out_r[i] += g_r * col[i];
                }
            }
        }
        (out_l, out_r)
    }

    /// Approximate heap footprint in bytes when stored as `f32` (used for `< 12 MiB` `Phi_0` checks).
    #[inline]
    #[must_use]
    pub fn f32_cache_bytes(&self) -> usize {
        let ch_mult = if self.mono_4lane { 1 } else { 2 };
        self.dim * self.num_frames * ch_mult * core::mem::size_of::<f32>()
    }
}

/// Packs `model`'s active tier `[w_ro_lr, g_di_lr]` into canonical `[26, 50, 98, 194]` vectors.
#[must_use]
pub fn pack_model_readout_weights(model: &SonaV5ModelF64, tier: Tier) -> (Vec<f64>, Vec<f64>) {
    let dim = tier_basis_dim(tier);
    let active_strips = SonaV5ModelF64::tier_strip_count(tier);
    let mut wl = vec![0.0_f64; dim];
    let mut wr = vec![0.0_f64; dim];
    for s in 0..active_strips {
        let base = strip_basis_col_offset(s);
        wl[base..base + SONA_V5_FEATURES_PER_STRIP].copy_from_slice(&model.strips[s].w_ro_lr[0]);
        wr[base..base + SONA_V5_FEATURES_PER_STRIP].copy_from_slice(&model.strips[s].w_ro_lr[1]);
    }
    wl[SONA_V5_G_DI_COL] = model.g_di_lr[0];
    wr[SONA_V5_G_DI_COL] = model.g_di_lr[1];
    (wl, wr)
}

/// Unpacks canonical `[26, 50, 98, 194]` readout vectors back into `model.strips[..].w_ro_lr`
/// and `model.g_di_lr` (optionally locking lower-tier indices `< unlock_from_col`).
pub fn unpack_readout_weights_into_model(
    model: &mut SonaV5ModelF64,
    tier: Tier,
    w_l: &[f64],
    w_r: &[f64],
    unlock_from_col: usize,
) {
    let active_strips = SonaV5ModelF64::tier_strip_count(tier);
    for s in 0..active_strips {
        let base = strip_basis_col_offset(s);
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            let col = base + f;
            if col >= unlock_from_col && col < w_l.len() && col < w_r.len() {
                model.strips[s].w_ro_lr[0][f] = w_l[col].clamp(-64.0, 64.0);
                model.strips[s].w_ro_lr[1][f] = w_r[col].clamp(-64.0, 64.0);
            }
        }
    }
    if SONA_V5_G_DI_COL >= unlock_from_col && SONA_V5_G_DI_COL < w_l.len() {
        model.g_di_lr[0] = w_l[SONA_V5_G_DI_COL].clamp(-8.0, 8.0);
        model.g_di_lr[1] = w_r[SONA_V5_G_DI_COL].clamp(-8.0, 8.0);
    }
}

/// Extracts exact `1x`-host-rate strip readout basis columns (`Phi`, downsampled via `HB31_LIVE`
/// when `cfg.oversample_factor == 2`) plus PDC-aligned `u_1x[n - PDC]` for `G_di`.
///
/// Guarantees exact linearity: filtering `Phi` via [`filter_basis_by_node2_acoustic`] and
/// contracting `model`'s `[w_ro_lr, g_di_lr]` reproduces `eval_v5_model_forward` to `< 1e-12`
/// (when `Op-T` wet & `Q_post` are inactive).
pub fn extract_v5_basis_matrix_1x(
    model: &SonaV5ModelF64,
    in_l: &[f64],
    in_r: &[f64],
    cfg: &SonaV5EvalConfig,
) -> Result<SonaV5BasisMatrix, TrainError> {
    let n = in_l.len().min(in_r.len());
    if n == 0 {
        return Err(TrainError::InvalidDimensions {
            context: "extract_v5_basis_matrix_1x",
            expected: 1,
            actual: 0,
        });
    }
    let active_strips = SonaV5ModelF64::tier_strip_count(cfg.tier);
    let dim = tier_basis_dim(cfg.tier);
    let sr = cfg.sample_rate_hz.max(44_100.0);
    let rate_bracket = os_rate_bracket_from_sr_hz(sr as f32);
    let decim47_table = decim47_live_table_index(rate_bracket);
    let sharp3_table = sharp3_table_index(rate_bracket);
    let m_core = if cfg.oversample_factor >= 2 && (sr as f32) <= OS_RATE_THRESH_192K_352K8_HZ {
        2
    } else {
        1
    };
    let use_sharp3 = m_core == 1 && (sr as f32) > OS_RATE_THRESH_192K_352K8_HZ;
    let f_s_core = sr * (m_core as f64);
    let pdc_samples = if m_core == 2 {
        CORE_PDC_LIVE_2X
    } else if use_sharp3 {
        CORE_PDC_BYPASS_1X
    } else {
        2
    };
    let single_input = (model.header_flags & DNBN_FLAG_SINGLE_INPUT) != 0;
    let mono_out = (model.header_flags & DNBN_FLAG_STEREO_OUT) == 0;
    let mono_4lane = cfg.allow_mono_4lane
        && single_input
        && mono_out
        && model.is_mono_4lane_eligible(cfg.tier)
        && in_l.iter().zip(in_r).all(|(&a, &b)| a == b);

    let q = &model.pooled_q;
    let q_resolved =
        OpNPreResolved::new_with_kappa(q.gamma_bc, q.zoh_hold_depth_48k(), q.kappa_h, q.beta_q, sr);
    let q_node0_mix = q.node0_mix.clamp(0.0, 1.0);
    let p_params = PooledPParamsF64::from_model(&model.pooled_p, sr, m_core);
    let node1_params = Node1BridgeParamsF64::from_route(&model.temporal_route, sr, m_core);

    let mut hb31_up = Hb31UpStateF64::default();
    let mut pooled_p = PooledPStateF64::default();
    let mut node1 = Node1BridgeStateF64::default();
    let mut strip_states = vec![StripStateF64::default(); active_strips];
    let mut q_pre_held = [0.0_f64; 2];

    // Per-strip binomial [1, 2, 1]/4 L_2 tap history and per-column DECIM47_LIVE / SHARP3 downsamplers.
    let mut l2_delay = vec![[[[0.0_f64; 12]; 2]; 2]; active_strips];
    let mut feat_dn = vec![Hb31DownStateF64::default(); active_strips * SONA_V5_FEATURES_PER_STRIP];
    let mut feat_sharp3 = if use_sharp3 {
        vec![Sharp3StateF64::default(); active_strips * SONA_V5_FEATURES_PER_STRIP]
    } else {
        Vec::new()
    };
    let mut u_ring = [[0.0_f64; 2]; 64];
    let mut u_pos = 0_usize;

    let mut cols_l = vec![0.0_f64; dim * n];
    let mut cols_r = vec![0.0_f64; dim * n];
    let mut tape = StripStepTapeF64::default();

    for t in 0..n {
        let u_in = [in_l[t], if single_input { in_l[t] } else { in_r[t] }];
        u_ring[u_pos] = u_in;
        let u_pdc = u_ring[u_pos.wrapping_sub(pdc_samples) & 63];
        u_pos = (u_pos + 1) & 63;
        cols_l[SONA_V5_G_DI_COL * n + t] = u_pdc[0];
        cols_r[SONA_V5_G_DI_COL * n + t] = if mono_4lane { u_pdc[0] } else { u_pdc[1] };

        let u_node0 = if q_node0_mix > 0.0 {
            let mut q_out = u_in;
            for ch in 0..2 {
                let (yt, _, _, _) = q_resolved.step_forward_frame(t, u_in[ch], &mut q_pre_held[ch]);
                q_out[ch] = yt;
            }
            [
                u_in[0] + q_node0_mix * (q_out[0] - u_in[0]),
                u_in[1] + q_node0_mix * (q_out[1] - u_in[1]),
            ]
        } else {
            u_in
        };

        let (node1_ret_core, _) = node1.exchange_host_frame(&node1_params);
        let u_subs = if m_core == 2 {
            hb31_up.step_stereo(u_node0)
        } else {
            [u_node0, [0.0; 2]]
        };

        let mut s1_cap = [[0.0_f64; 2]; 2];
        // Collect [sub][strip][feat][ch] for this host frame.
        let mut sub_feats = vec![[[[0.0_f64; 2]; SONA_V5_FEATURES_PER_STRIP]; 2]; active_strips];
        for sub in 0..m_core {
            let (p_car, sub_inj, _) = pooled_p.step_forward_sub(&p_params, u_subs[sub]);
            let u_strip = [u_subs[sub][0] + sub_inj[0], u_subs[sub][1] + sub_inj[1]];
            for s in 0..active_strips {
                let g_s = cfg.g_strip[s].clamp(0.0, 4.0);
                let out = step_strip_forward_f64(
                    &model.strips[s],
                    g_s,
                    u_strip,
                    p_car,
                    node1_ret_core[sub],
                    f_s_core,
                    mono_4lane,
                    &mut strip_states[s],
                    Some(&mut tape),
                );
                if s == 0 && node1_params.active {
                    s1_cap[sub] = out.s1_mean_lr;
                }
                let (l2_cur, l4_cur) = tape.l2_and_l4_taps();
                let d0 = l2_delay[s][0];
                let d1 = l2_delay[s][1];
                l2_delay[s][1] = d0;
                l2_delay[s][0] = l2_cur;
                for f in 0..12 {
                    let l2_al_l = 0.25 * ((l2_cur[0][f] + d1[0][f]) + 2.0 * d0[0][f]);
                    let l2_al_r = if mono_4lane {
                        l2_al_l
                    } else {
                        0.25 * ((l2_cur[1][f] + d1[1][f]) + 2.0 * d0[1][f])
                    };
                    sub_feats[s][sub][f] = [g_s * l2_al_l, g_s * l2_al_r];
                    sub_feats[s][sub][12 + f] = [
                        g_s * l4_cur[0][f],
                        g_s * if mono_4lane {
                            l4_cur[0][f]
                        } else {
                            l4_cur[1][f]
                        },
                    ];
                }
            }
        }
        if node1_params.active {
            node1.prev_s1_send = s1_cap;
        }

        for s in 0..active_strips {
            let col_base = strip_basis_col_offset(s);
            let dn_base = s * SONA_V5_FEATURES_PER_STRIP;
            for f in 0..SONA_V5_FEATURES_PER_STRIP {
                let val = if m_core == 2 {
                    feat_dn[dn_base + f].step_stereo_with_table(
                        sub_feats[s][0][f],
                        sub_feats[s][1][f],
                        decim47_table,
                    )
                } else if use_sharp3 {
                    feat_sharp3[dn_base + f].step_stereo(sub_feats[s][0][f], sharp3_table)
                } else {
                    sub_feats[s][0][f]
                };
                let col = col_base + f;
                cols_l[col * n + t] = val[0];
                cols_r[col * n + t] = val[1];
            }
        }
    }

    Ok(SonaV5BasisMatrix {
        dim,
        num_frames: n,
        tier: cfg.tier,
        mono_4lane,
        cols_l,
        cols_r,
    })
}

/// Filters every column of `phi` through `model`'s `Node 2` acoustic cascade
/// `H_ac = trim * polarity * (tank_dry_mix + T_sparse_ER) * (1 + T_dense + L_modal)` (with `G_di`
/// entering `s_cab` directly before `T_sparse_ER`), producing `Psi = H_ac * Phi`.
#[must_use]
pub fn filter_basis_by_node2_acoustic(
    phi: &SonaV5BasisMatrix,
    model: &SonaV5ModelF64,
    cfg: &SonaV5EvalConfig,
) -> SonaV5BasisMatrix {
    let n = phi.num_frames;
    let dim = phi.dim;
    let n_dense = SonaV5ModelF64::tier_t_dense_taps(cfg.tier);
    let n_modal = SonaV5ModelF64::tier_l_modal_count(cfg.tier);
    let n_er = SonaV5ModelF64::tier_t_sparse_er_count(cfg.tier);
    let l_modal: Vec<ResolvedLModalF64> = (0..n_modal)
        .map(|i| ResolvedLModalF64::from_biquad(&model.l_modal[i], cfg.sample_rate_hz))
        .collect();
    let er_taps: Vec<ResolvedSparseErTapF64> = (0..n_er)
        .map(|i| ResolvedSparseErTapF64::from_tap(&model.t_sparse_er[i], cfg.sample_rate_hz))
        .collect();
    let polarity_sign = if (model.header_flags & DNBN_FLAG_WET_POLARITY_INV) != 0 {
        -1.0
    } else {
        1.0
    };
    let scale = polarity_sign * model.tier_gain_trim[cfg.tier.index()].clamp(0.0625, 16.0);
    let dry_mix = cfg.tank_dry_mix;

    let s1_params = Node2Step1Params {
        n_dense,
        t_dense_l: &model.t_dense_l,
        t_dense_r: &model.t_dense_r,
        n_modal,
        l_modal: &l_modal,
        g_di_lr: [0.0, 0.0],
        pdc_samples: 0,
        mono_fast: phi.mono_4lane,
    };

    let mut psi_l = vec![0.0_f64; dim * n];
    let mut psi_r = vec![0.0_f64; dim * n];
    let mut n2_state = Node2CabAndErStateF64::default();

    for col in 0..dim {
        if col == SONA_V5_AUX_COL {
            continue;
        }
        let src_l = phi.col_l(col);
        let src_r = phi.col_r(col);
        let dst_l = &mut psi_l[col * n..(col + 1) * n];
        let dst_r = &mut psi_r[col * n..(col + 1) * n];

        if col == SONA_V5_G_DI_COL {
            // G_di injects into s_cab AFTER (1 + T_dense + L_modal) and BEFORE (dry_mix + T_sparse_ER).
            apply_er_only_1col(
                src_l,
                src_r,
                &er_taps,
                dry_mix,
                scale,
                phi.mono_4lane,
                dst_l,
                dst_r,
            );
            continue;
        }

        // Skip zero columns cleanly.
        if src_l.iter().all(|&v| v == 0.0) && src_r.iter().all(|&v| v == 0.0) {
            continue;
        }
        reset_node2_state(&mut n2_state);
        for t in 0..n {
            let (s_cab, er_acc, _) = step_node2_cab_and_er_forward(
                &mut n2_state,
                [src_l[t], src_r[t]],
                [0.0, 0.0],
                &s1_params,
                &er_taps,
                false,
            );
            dst_l[t] = scale * (dry_mix * s_cab[0] + er_acc[0]);
            dst_r[t] = if phi.mono_4lane {
                dst_l[t]
            } else {
                scale * (dry_mix * s_cab[1] + er_acc[1])
            };
        }
    }

    SonaV5BasisMatrix {
        dim,
        num_frames: n,
        tier: phi.tier,
        mono_4lane: phi.mono_4lane,
        cols_l: psi_l,
        cols_r: psi_r,
    }
}

fn reset_node2_state(st: &mut Node2CabAndErStateF64) {
    st.u_1x_ring.fill([0.0; 2]);
    st.u_1x_pos = 0;
    st.s_core_ring.fill([0.0; 2]);
    st.s_core_pos = 0;
    st.l_modal_s1.fill([0.0; 2]);
    st.l_modal_s2.fill([0.0; 2]);
    st.s_cab_ring.fill([0.0; 2]);
    st.s_cab_pos = 0;
    st.er_damp.fill([0.0; 2]);
}

#[allow(clippy::too_many_arguments)]
fn apply_er_only_1col(
    src_l: &[f64],
    src_r: &[f64],
    er_taps: &[ResolvedSparseErTapF64],
    dry_mix: f64,
    scale: f64,
    mono_fast: bool,
    dst_l: &mut [f64],
    dst_r: &mut [f64],
) {
    let n = src_l.len();
    let mut ring = vec![[0.0_f64; 2]; ER_SPARSE_RING_CAP];
    let mut damp = vec![[0.0_f64; 2]; er_taps.len()];
    let mut pos = 0_usize;
    let num_ch = if mono_fast { 1 } else { 2 };

    for t in 0..n {
        let s_cab = [src_l[t], if mono_fast { src_l[t] } else { src_r[t] }];
        ring[pos] = s_cab;
        let mut er_acc = [0.0_f64; 2];
        for (r, tap) in er_taps.iter().enumerate() {
            if !tap.active {
                continue;
            }
            let idx0 = pos.wrapping_sub(tap.d_int) & ER_SPARSE_RING_MASK;
            let idx1 = pos.wrapping_sub(tap.d_int + 1) & ER_SPARSE_RING_MASK;
            let x0 = ring[idx0];
            let x1 = ring[idx1];
            let one_m_f = 1.0 - tap.frac;
            let one_m_p = 1.0 - tap.damp_p;
            for ch in 0..num_ch {
                let raw = one_m_f * x0[ch] + tap.frac * x1[ch];
                let y = if tap.has_damp {
                    let ny = one_m_p * raw + tap.damp_p * damp[r][ch];
                    damp[r][ch] = ny;
                    ny
                } else {
                    raw
                };
                er_acc[ch] += tap.gain[ch] * y;
            }
        }
        pos = (pos + 1) & ER_SPARSE_RING_MASK;
        dst_l[t] = scale * (dry_mix * s_cab[0] + er_acc[0]);
        dst_r[t] = if mono_fast {
            dst_l[t]
        } else {
            scale * (dry_mix * s_cab[1] + er_acc[1])
        };
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use crate::solver::eval::eval_v5_model_forward;
    use crate::solver::model::{LModalBiquadF64, SparseErTapF64};

    use super::*;

    #[test]
    fn test_varpro_basis_and_node2_filtering_match_v5_forward_to_1e12() {
        let sr = 48_000.0;
        let n = 512;
        let mut model = SonaV5ModelF64::new(sr);
        model.g_di_lr = [0.18, -0.14];
        model.strips[0].w_in_mid = [0.6, 0.4, 0.3, 0.2];
        model.strips[0].w_in_side = [0.2, -0.15, 0.1, 0.05];
        model.strips[0].stages_s[0].drive = [1.8, 1.2, 0.9, 1.5];
        model.strips[0].stages_s[0].lin_mix = [0.2, 0.4, 0.5, 0.3];
        model.strips[0].w_ro_lr[0][0] = 0.25;
        model.strips[0].w_ro_lr[0][12] = 0.55;
        model.strips[0].w_ro_lr[0][17] = -0.18;
        model.strips[0].w_ro_lr[1][4] = -0.22;
        model.strips[0].w_ro_lr[1][12] = 0.48;
        model.strips[0].w_ro_lr[1][21] = 0.15;
        model.t_dense_l[0] = 0.12;
        model.t_dense_l[3] = -0.08;
        model.t_dense_r[1] = -0.10;
        model.l_modal[0] = LModalBiquadF64 {
            log2_fc_hz: 240.0_f64.log2(),
            k: 0.22,
            b_gamma: 1.0,
            w_lp_l: 0.25,
            w_lp_r: 0.20,
            w_bp_l: -0.15,
            w_bp_r: 0.18,
            ..LModalBiquadF64::default()
        };
        model.t_sparse_er[0] = SparseErTapF64 {
            delay_samples_48k: 64.5,
            gain_l: 0.22,
            gain_r: -0.18,
            damp_log2_fc_hz: 4_000.0_f64.log2(),
        };

        let in_l: Vec<f64> = (0..n)
            .map(|i| {
                0.4 * (TAU * 220.0 * (i as f64) / sr).sin()
                    + 0.15 * (TAU * 710.0 * (i as f64) / sr).cos()
            })
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|i| {
                0.35 * (TAU * 260.0 * (i as f64) / sr).cos()
                    - 0.18 * (TAU * 530.0 * (i as f64) / sr).sin()
            })
            .collect();

        for os in [1_u16, 2_u16] {
            let cfg = SonaV5EvalConfig {
                tier: Tier::Lite,
                sample_rate_hz: sr,
                oversample_factor: os,
                ..SonaV5EvalConfig::default()
            };
            let fwd = eval_v5_model_forward(&model, &in_l, &in_r, &cfg).unwrap();
            let phi = extract_v5_basis_matrix_1x(&model, &in_l, &in_r, &cfg).unwrap();
            let psi = filter_basis_by_node2_acoustic(&phi, &model, &cfg);
            let (out_l, out_r) = psi.contract_model_readout(&model);
            let mut max_err = 0.0_f64;
            for i in 0..n {
                max_err = max_err
                    .max((out_l[i] - fwd.out_l[i]).abs())
                    .max((out_r[i] - fwd.out_r[i]).abs());
            }
            assert!(
                max_err < 1.0e-12,
                "os={os}x basis+Node2 linearity mismatch: max_err={max_err:.3e}"
            );
        }
    }
}
