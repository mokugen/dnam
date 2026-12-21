//! Exact `1x`-host-rate `SONA v5.0` Strip-Highway linear-readout basis extraction (`Phi`,
//! `28` features per strip: `8` binomial-aligned `L_2 [LP, BP]` + `8` `L_4 [LP, BP]` +
//! `12` `L_5 [LP, BP, HP]`) and `1x` `T` reflection column filtering
//! (`Psi = trim * polarity * (1 + g_refl * T_refl) * Phi_strips`, `Psi_{G_di} = trim * polarity * u_pdc`)
//! sharing the canonical `[30, 58, 114, 226 <= 256]` nested block layout across `VarPro`,
//! Block-Triangular `STAT`, and Constructive Strip Boosting (`ADR-0030`,
//! `ref[train.pipeline.nested-varpro-schur]`, `ref[train.pipeline.isomorphism-parity]`).

use dnam_kernels::SONA_V5_FEATURES_PER_STRIP;
use dnam_vm::Tier;
use dnam_vm::bin::DNBN_FLAG_WET_POLARITY_INV;

use crate::error::TrainError;
use crate::solver::eval::SonaV5EvalConfig;
use crate::solver::eval::chunked::{ResolvedEvalPlan, tier_strip_range_by_idx};
use crate::solver::eval::d0_front_bptt::{D0FrontStateF64, step_d0_front_forward_f64};
use crate::solver::eval::hb31::{Hb31DownStateF64, Hb31UpStateF64, Sharp3StateF64};
use crate::solver::eval::strip_bptt::{
    StripHighwayInF64, StripStateF64, StripStepTapeF64, step_strip_forward_f64,
};
use crate::solver::eval::t_refl_bptt::{
    ColumnReflFilterSpec, HydratedReflBankF64, U1X_RING_CAP, filter_column_by_hydrated_t_refl_f64,
    filter_column_by_hydrated_t_refl_pss_f64,
};
use crate::solver::model::SonaV5ModelF64;
use crate::solver::pooled::op_t_quad::bank::step_op_t_bank_highway_frame_fwd;
use crate::solver::pooled::op_t_quad::forward::{OpTQuadStepState, OpTTopRead};

/// Canonical nested `STAT` / `VarPro` block widths `[Lite, Full, Pro, Ultra]` (`sum = 226 <= 256`).
///
/// - Block 0 (`Lite`): `28` (`Strip 0`) + `2` (`G_di` + reserved auxiliary slot) = `30`
/// - Block 1 (`Full`): `28` (`Strip 1`) -> cumulative `58`
/// - Block 2 (`Pro`): `56` (`Strips 2..4`) -> cumulative `114`
/// - Block 3 (`Ultra`): `112` (`Strips 4..8`) -> cumulative `226 <= 256`
pub const SONA_V5_TIER_BLOCK_DIMS: [usize; 4] = [
    SONA_V5_FEATURES_PER_STRIP + 2,
    SONA_V5_FEATURES_PER_STRIP,
    2 * SONA_V5_FEATURES_PER_STRIP,
    4 * SONA_V5_FEATURES_PER_STRIP,
];

/// Cumulative active basis dimensions `[30, 58, 114, 226]` across `[Lite, Full, Pro, Ultra]`.
pub const SONA_V5_TIER_CUMULATIVE_DIMS: [usize; 4] = [
    SONA_V5_TIER_BLOCK_DIMS[0],
    SONA_V5_TIER_BLOCK_DIMS[0] + SONA_V5_TIER_BLOCK_DIMS[1],
    SONA_V5_TIER_BLOCK_DIMS[0] + SONA_V5_TIER_BLOCK_DIMS[1] + SONA_V5_TIER_BLOCK_DIMS[2],
    SONA_V5_TIER_BLOCK_DIMS[0]
        + SONA_V5_TIER_BLOCK_DIMS[1]
        + SONA_V5_TIER_BLOCK_DIMS[2]
        + SONA_V5_TIER_BLOCK_DIMS[3],
];

/// Column index of `G_di` (`u_1x[n - PDC]`) inside Block 0 (`Lite`, `col = 28`).
pub const SONA_V5_G_DI_COL: usize = SONA_V5_FEATURES_PER_STRIP;

/// Reserved auxiliary column inside Block 0 (`col = 29`, keeping Block 0 width `= 30`).
pub const SONA_V5_AUX_COL: usize = SONA_V5_FEATURES_PER_STRIP + 1;

const _: () = assert!(SONA_V5_FEATURES_PER_STRIP == 28);
const _: () = assert!(SONA_V5_TIER_BLOCK_DIMS[0] == 30);
const _: () = assert!(SONA_V5_TIER_CUMULATIVE_DIMS[1] == 58);
const _: () = assert!(SONA_V5_TIER_CUMULATIVE_DIMS[2] == 114);
const _: () = assert!(SONA_V5_TIER_CUMULATIVE_DIMS[3] == 226);
const _: () = assert!(SONA_V5_TIER_CUMULATIVE_DIMS[3] <= 256);

/// Returns the starting column index in the canonical `[30, 58, 114, 226]` layout for strip `s`.
#[inline]
#[must_use]
pub const fn strip_basis_col_offset(strip_idx: usize) -> usize {
    if strip_idx == 0 {
        0
    } else {
        SONA_V5_TIER_BLOCK_DIMS[0] + (strip_idx - 1) * SONA_V5_FEATURES_PER_STRIP
    }
}

/// Returns the cumulative basis dimension `[30, 58, 114, 226]` for `tier`.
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
    /// Active basis column count (`[30, 58, 114, 226]`).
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

/// Packs `model`'s active tier `[w_ro_lr, g_di_lr]` into canonical `[30, 58, 114, 226]` vectors.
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

/// Unpacks canonical `[30, 58, 114, 226]` readout vectors back into `model.strips[..].w_ro_lr`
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

/// Extracts exact `1x`-host-rate Strip-Highway `28`-feature readout basis columns (`Phi`,
/// downsampled via `DECIM47_LIVE` when `m_core == 2` or `SHARP3` when `m_core == 1`) plus
/// PDC-aligned `u_1x[n - PDC]` for `G_di`.
///
/// Guarantees exact linearity: filtering `Phi` via [`filter_basis_by_t_reflections`] and
/// contracting `model`'s `[w_ro_lr, g_di_lr]` reproduces `eval_v5_model_forward` to `< 1e-12`
/// (when `Op-T` wet quads & `Q_post` are inactive and `W_ro_eff` is within `[-64, 64]`).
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
    let sr = cfg.sample_rate_hz.max(44_100.0);
    if let Some(np) = cfg.pss_period_frames
        && let Some(pss_st) = crate::solver::eval::compute_v5_model_pss_initial_state(
            model,
            &in_l[..n],
            &in_r[..n],
            cfg,
            np,
        )?
    {
        return Ok(extract_v5_basis_matrix_1x_pss(
            model,
            &in_l[..n],
            &in_r[..n],
            cfg,
            np,
            &pss_st,
        ));
    }
    let plan = ResolvedEvalPlan::build(model, cfg, &in_l[..n], &in_r[..n]);
    let active_strips = plan.active_strips;
    let dim = tier_basis_dim(cfg.tier);

    let mut d0_front = D0FrontStateF64::default();
    let mut q_pre_held = [0.0_f64; 2];
    let mut hb31_up = Hb31UpStateF64::default();
    let mut vt_up = [Hb31UpStateF64::default(); 4];
    let mut pooled_p = plan.p_params.initial_state();
    let mut strip_states = vec![StripStateF64::default(); active_strips];
    let mut hb31_dn = Hb31DownStateF64::default();
    let mut sharp3 = Sharp3StateF64::default();
    let mut prefix_dn = [Hb31DownStateF64::default(); 3];
    let mut prefix_sharp3 = [Sharp3StateF64::default(); 3];
    let mut op_t_fwd = plan.init_op_t_bank(model, n, sr, false);

    // Per-strip binomial [1, 2, 1] / 4 L_2 tap history (8 features: LP_2[0..4], BP_2[0..4]).
    let mut l2_delay = vec![[[[0.0_f64; 8]; 2]; 2]; active_strips];
    let n_feat_total = active_strips * SONA_V5_FEATURES_PER_STRIP;
    let mut feat_dn = if plan.m_core == 2 {
        vec![Hb31DownStateF64::default(); n_feat_total]
    } else {
        Vec::new()
    };
    let mut feat_sharp3 = if plan.m_core == 1 {
        vec![Sharp3StateF64::default(); n_feat_total]
    } else {
        Vec::new()
    };
    let mut u_ring = [[0.0_f64; 2]; U1X_RING_CAP];
    let mut u_pos = 0_usize;

    let mut cols_l = vec![0.0_f64; dim * n];
    let mut cols_r = vec![0.0_f64; dim * n];
    let mut tape = StripStepTapeF64::default();
    let mut sub_feats = vec![[[[0.0_f64; 2]; SONA_V5_FEATURES_PER_STRIP]; 2]; active_strips];

    for t in 0..n {
        let u_in = [in_l[t], if plan.single_input { in_l[t] } else { in_r[t] }];
        u_ring[u_pos] = u_in;
        let pdc_c = plan.pdc_samples.min(U1X_RING_CAP - 1);
        let u_pdc = u_ring[(u_pos + U1X_RING_CAP - pdc_c) & (U1X_RING_CAP - 1)];
        u_pos = (u_pos + 1) & (U1X_RING_CAP - 1);
        cols_l[SONA_V5_G_DI_COL * n + t] = u_pdc[0];
        cols_r[SONA_V5_G_DI_COL * n + t] = if plan.mono_4lane { u_pdc[0] } else { u_pdc[1] };

        let tops: [Option<OpTTopRead>; 4] = core::array::from_fn(|q| {
            op_t_fwd[q]
                .as_ref()
                .map(OpTQuadStepState::step_top_of_frame_read)
        });
        let mut vt_1x = [[0.0_f64; 2]; 4];
        if plan.max_vt_q > 0 && plan.op_t_gain != 0.0 {
            let mut cum_vt = [0.0_f64; 2];
            for q in 0..plan.max_vt_q {
                if plan.cb_masks[q] != 0
                    && let Some(top) = tops[q].as_ref()
                {
                    for k in 0..4 {
                        let v = top.cb_v_read[k];
                        let w = model.temporal_route.opt_to_lr[q * 4 + k];
                        cum_vt[0] += v * w[0];
                        cum_vt[1] += v * w[1];
                    }
                }
                vt_1x[q] = [plan.op_t_gain * cum_vt[0], plan.op_t_gain * cum_vt[1]];
            }
        }

        let u_d0 = step_d0_front_forward_f64(&plan.d0_params, u_in, &mut d0_front, None);
        let u_front = if plan.q_pre_mix > 0.0 {
            let mut q_out = u_d0;
            for ch in 0..2 {
                q_out[ch] = plan
                    .q_resolved
                    .step_forward_frame(t, u_d0[ch], &mut q_pre_held[ch])
                    .0;
            }
            [
                u_d0[0] + plan.q_pre_mix * (q_out[0] - u_d0[0]),
                u_d0[1] + plan.q_pre_mix * (q_out[1] - u_d0[1]),
            ]
        } else {
            u_d0
        };

        let u_subs = if plan.m_core == 2 {
            hb31_up.step_stereo(u_front)
        } else {
            [u_front, [0.0; 2]]
        };
        let mut vt_subs = [[[0.0_f64; 2]; 2]; 4];
        for ti in 0..4 {
            if (plan.vt_tier_active_mask & (1_u8 << ti)) != 0 {
                vt_subs[ti] = if plan.m_core == 2 {
                    vt_up[ti].step_stereo(vt_1x[ti])
                } else {
                    [vt_1x[ti], [0.0; 2]]
                };
            }
        }

        let mut y_subs = [[0.0_f64; 2]; 2];
        let mut prefix_subs = [[[0.0_f64; 2]; 2]; 3];
        for sub in 0..plan.m_core {
            let (p_car, sub_inj, _) = pooled_p.step_forward_sub(&plan.p_params, u_subs[sub]);
            let u_strip = [u_subs[sub][0] + sub_inj[0], u_subs[sub][1] + sub_inj[1]];
            let mut cum = [0.0_f64; 2];
            for ti in 0..=plan.max_tier_idx {
                let s_core_lt = if ti == 0 { [0.0; 2] } else { cum };
                let hwy_in = StripHighwayInF64 {
                    u_in: u_strip,
                    s_core_lt,
                    v_t: vt_subs[ti][sub],
                };
                let rng = tier_strip_range_by_idx(ti);
                let mut st_outs = [[0.0_f64; 2]; 4];
                for (local_k, s) in rng.clone().enumerate() {
                    let g_s = cfg.g_strip[s].clamp(0.0, 4.0);
                    st_outs[local_k] = step_strip_forward_f64(
                        &model.strips[s],
                        g_s,
                        hwy_in,
                        p_car,
                        plan.f_s_core,
                        plan.mono_4lane,
                        &mut strip_states[s],
                        Some(&mut tape),
                    )
                    .out_lr;

                    let (l2_cur, post_cur) =
                        tape.readout_28_taps_with_modal_gauge(&model.strips[s].post_s3_b_modal);
                    let d0 = l2_delay[s][0];
                    let d1 = l2_delay[s][1];
                    l2_delay[s][1] = d0;
                    l2_delay[s][0] = l2_cur;
                    for f in 0..8 {
                        let l2_al_l = 0.25 * ((l2_cur[0][f] + d1[0][f]) + 2.0 * d0[0][f]);
                        let l2_al_r = if plan.mono_4lane {
                            l2_al_l
                        } else {
                            0.25 * ((l2_cur[1][f] + d1[1][f]) + 2.0 * d0[1][f])
                        };
                        sub_feats[s][sub][f] = [g_s * l2_al_l, g_s * l2_al_r];
                    }
                    for f in 0..20 {
                        let pl = post_cur[0][f];
                        let pr = if plan.mono_4lane { pl } else { post_cur[1][f] };
                        sub_feats[s][sub][8 + f] = [g_s * pl, g_s * pr];
                    }
                }
                let delta = match rng.len() {
                    1 => st_outs[0],
                    2 => [st_outs[0][0] + st_outs[1][0], st_outs[0][1] + st_outs[1][1]],
                    _ => [
                        (st_outs[0][0] + st_outs[1][0]) + (st_outs[2][0] + st_outs[3][0]),
                        (st_outs[0][1] + st_outs[1][1]) + (st_outs[2][1] + st_outs[3][1]),
                    ],
                };
                cum = if ti == 0 {
                    delta
                } else {
                    [cum[0] + delta[0], cum[1] + delta[1]]
                };
                if ti < 3 && (plan.prefix_decim_mask & (1_u8 << ti)) != 0 {
                    prefix_subs[ti][sub] = cum;
                }
            }
            y_subs[sub] = cum;
        }

        let y_strips = if plan.m_core == 2 {
            hb31_dn.step_stereo_with_table(y_subs[0], y_subs[1], plan.decim47_table)
        } else {
            sharp3.step_stereo(y_subs[0], plan.sharp3_table)
        };
        let mut causal_prefixes = [[0.0_f64; 2]; 3];
        for q in 0..3 {
            if (plan.prefix_decim_mask & (1_u8 << q)) != 0 {
                causal_prefixes[q] = if plan.m_core == 2 {
                    prefix_dn[q].step_stereo_with_table(
                        prefix_subs[q][0],
                        prefix_subs[q][1],
                        plan.decim47_table,
                    )
                } else {
                    prefix_sharp3[q].step_stereo(prefix_subs[q][0], plan.sharp3_table)
                };
            }
        }
        let _ = step_op_t_bank_highway_frame_fwd(
            &mut op_t_fwd,
            &tops,
            plan.active_quads,
            plan.quad_vt_causal_mask,
            y_strips,
            &causal_prefixes,
            u_front,
            plan.quad_uin_send,
        );

        for s in 0..active_strips {
            let col_base = strip_basis_col_offset(s);
            let dn_base = s * SONA_V5_FEATURES_PER_STRIP;
            for f in 0..SONA_V5_FEATURES_PER_STRIP {
                let val = if plan.m_core == 2 {
                    feat_dn[dn_base + f].step_stereo_with_table(
                        sub_feats[s][0][f],
                        sub_feats[s][1][f],
                        plan.decim47_table,
                    )
                } else {
                    feat_sharp3[dn_base + f].step_stereo(sub_feats[s][0][f], plan.sharp3_table)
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
        mono_4lane: plan.mono_4lane,
        cols_l,
        cols_r,
    })
}

/// Filters every strip column of `phi` through `model`'s unified `1x` `T` continuous-lag damped
/// reflection bank `trim * polarity * (1 + g_refl * T_refl)` while scaling `G_di` (`col = 28`)
/// directly by `trim * polarity` (since `G_di * u_pdc` sums after `T_refl` in `dnam-vm`).
#[must_use]
pub fn filter_basis_by_t_reflections(
    phi: &SonaV5BasisMatrix,
    model: &SonaV5ModelF64,
    cfg: &SonaV5EvalConfig,
) -> SonaV5BasisMatrix {
    let n = phi.num_frames;
    let dim = phi.dim;
    let n_refl = SonaV5ModelF64::tier_t_refl_count(cfg.tier);
    let sr = cfg.sample_rate_hz.max(44_100.0);
    let polarity_sign = if (model.header_flags & DNBN_FLAG_WET_POLARITY_INV) != 0 {
        -1.0
    } else {
        1.0
    };
    let scale = polarity_sign * model.tier_gain_trim[cfg.tier.index()].clamp(0.0625, 16.0);
    let g_refl = cfg.t_refl_gain;
    let bank = HydratedReflBankF64::hydrate(&model.t_reflections[..], n_refl, sr);
    let any_refl = g_refl != 0.0 && !bank.is_empty();

    let mut psi_l = vec![0.0_f64; dim * n];
    let mut psi_r = vec![0.0_f64; dim * n];

    for col in 0..dim {
        if col == SONA_V5_AUX_COL {
            continue;
        }
        let src_l = phi.col_l(col);
        let src_r = phi.col_r(col);
        let dst_l = &mut psi_l[col * n..(col + 1) * n];
        let dst_r = &mut psi_r[col * n..(col + 1) * n];

        if src_l.iter().all(|&v| v == 0.0) && src_r.iter().all(|&v| v == 0.0) {
            continue;
        }

        if col == SONA_V5_G_DI_COL || !any_refl {
            for t in 0..n {
                dst_l[t] = scale * src_l[t];
                dst_r[t] = if phi.mono_4lane {
                    dst_l[t]
                } else {
                    scale * src_r[t]
                };
            }
            continue;
        }

        let col_spec = ColumnReflFilterSpec {
            mono_4lane: phi.mono_4lane,
            include_direct: true,
            scale,
            g_refl,
        };
        if let Some(np) = cfg.pss_period_frames
            && np >= crate::solver::eval::PSS_MIN_PERIOD_FRAMES
            && n >= np
            && n.is_multiple_of(np)
        {
            filter_column_by_hydrated_t_refl_pss_f64(
                &bank, src_l, src_r, np, col_spec, dst_l, dst_r,
            );
        } else {
            filter_column_by_hydrated_t_refl_f64(&bank, src_l, src_r, col_spec, dst_l, dst_r);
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

fn extract_v5_basis_matrix_1x_pss(
    model: &SonaV5ModelF64,
    in_l: &[f64],
    in_r: &[f64],
    cfg: &SonaV5EvalConfig,
    np: usize,
    pss_st: &crate::solver::eval::SonaV5EvalState,
) -> SonaV5BasisMatrix {
    let n = in_l.len();
    let num_periods = n / np;
    let plan = ResolvedEvalPlan::build(model, cfg, &in_l[..np], &in_r[..np]);
    let active_strips = plan.active_strips;
    let dim = tier_basis_dim(cfg.tier);

    let mut d0_front = pss_st.d0_front;
    let mut hb31_up = pss_st.hb31_up;
    let mut pooled_p = pss_st.pooled_p;
    let mut strip_states = pss_st.strips[..active_strips].to_vec();

    let mut cols_l = vec![0.0_f64; dim * n];
    let mut cols_r = vec![0.0_f64; dim * n];
    let pdc_c = plan.pdc_samples.min(U1X_RING_CAP - 1);
    for t in 0..np {
        let src_t = (t + np - (pdc_c % np)) % np;
        let ul = in_l[src_t];
        let ur = if plan.single_input || plan.mono_4lane {
            ul
        } else {
            in_r[src_t]
        };
        for r in 0..num_periods {
            cols_l[SONA_V5_G_DI_COL * n + r * np + t] = ul;
            cols_r[SONA_V5_G_DI_COL * n + r * np + t] = ur;
        }
    }

    // Record raw 1-period core-rate L_2 and post-S_3 taps so binomial L_2 alignment and DECIM47/SHARP3
    // wrap circularly modulo `np` at exact PSS (`0-ULP` parity with `eval_v5_model_pss_forward`).
    let mp = np * plan.m_core;
    let mut raw_l2 = vec![vec![[[0.0_f64; 8]; 2]; mp]; active_strips];
    let mut raw_post = vec![vec![[[0.0_f64; 20]; 2]; mp]; active_strips];
    let mut tape = StripStepTapeF64::default();
    for t in 0..np {
        let u_in = [in_l[t], if plan.single_input { in_l[t] } else { in_r[t] }];
        let u_front = step_d0_front_forward_f64(&plan.d0_params, u_in, &mut d0_front, None);
        let u_subs = if plan.m_core == 2 {
            hb31_up.step_stereo(u_front)
        } else {
            [u_front, [0.0; 2]]
        };
        for sub in 0..plan.m_core {
            let m = t * plan.m_core + sub;
            let (p_car, sub_inj, _) = pooled_p.step_forward_sub(&plan.p_params, u_subs[sub]);
            let u_strip = [u_subs[sub][0] + sub_inj[0], u_subs[sub][1] + sub_inj[1]];
            let mut cum = [0.0_f64; 2];
            for ti in 0..=plan.max_tier_idx {
                let hwy_in = StripHighwayInF64 {
                    u_in: u_strip,
                    s_core_lt: if ti == 0 { [0.0; 2] } else { cum },
                    v_t: [0.0; 2],
                };
                let rng = tier_strip_range_by_idx(ti);
                let mut st_outs = [[0.0_f64; 2]; 4];
                for (local_k, s) in rng.clone().enumerate() {
                    let g_s = cfg.g_strip[s].clamp(0.0, 4.0);
                    st_outs[local_k] = step_strip_forward_f64(
                        &model.strips[s],
                        g_s,
                        hwy_in,
                        p_car,
                        plan.f_s_core,
                        plan.mono_4lane,
                        &mut strip_states[s],
                        Some(&mut tape),
                    )
                    .out_lr;
                    let (l2_c, post_c) =
                        tape.readout_28_taps_with_modal_gauge(&model.strips[s].post_s3_b_modal);
                    raw_l2[s][m] = l2_c;
                    raw_post[s][m] = post_c;
                }
                let delta = match rng.len() {
                    1 => st_outs[0],
                    2 => [st_outs[0][0] + st_outs[1][0], st_outs[0][1] + st_outs[1][1]],
                    _ => [
                        (st_outs[0][0] + st_outs[1][0]) + (st_outs[2][0] + st_outs[3][0]),
                        (st_outs[0][1] + st_outs[1][1]) + (st_outs[2][1] + st_outs[3][1]),
                    ],
                };
                cum = if ti == 0 {
                    delta
                } else {
                    [cum[0] + delta[0], cum[1] + delta[1]]
                };
            }
        }
    }

    for s in 0..active_strips {
        let g_s = cfg.g_strip[s].clamp(0.0, 4.0);
        let col_base = strip_basis_col_offset(s);
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            let mut feat_subs = vec![[0.0_f64; 2]; mp];
            if f < 8 {
                for m in 0..mp {
                    let m1 = (m + mp - 1) % mp;
                    let m2 = (m + mp - 2) % mp;
                    let l2_l = 0.25
                        * ((raw_l2[s][m][0][f] + raw_l2[s][m2][0][f]) + 2.0 * raw_l2[s][m1][0][f]);
                    let l2_r = if plan.mono_4lane {
                        l2_l
                    } else {
                        0.25 * ((raw_l2[s][m][1][f] + raw_l2[s][m2][1][f])
                            + 2.0 * raw_l2[s][m1][1][f])
                    };
                    feat_subs[m] = [g_s * l2_l, g_s * l2_r];
                }
            } else {
                let pf = f - 8;
                for m in 0..mp {
                    let pl = raw_post[s][m][0][pf];
                    let pr = if plan.mono_4lane {
                        pl
                    } else {
                        raw_post[s][m][1][pf]
                    };
                    feat_subs[m] = [g_s * pl, g_s * pr];
                }
            }
            let col = col_base + f;
            if plan.m_core == 2 {
                let mut dn = Hb31DownStateF64::default();
                for k in 0..dnam_kernels::DECIM47_HIST_LEN {
                    let src_t = (np - 1 - (k % np)) % np;
                    dn.even_hist[k] = feat_subs[2 * src_t];
                    dn.odd_delay[k] = feat_subs[2 * src_t + 1];
                }
                for t in 0..np {
                    let val = dn.step_stereo_with_table(
                        feat_subs[2 * t],
                        feat_subs[2 * t + 1],
                        plan.decim47_table,
                    );
                    for r in 0..num_periods {
                        cols_l[col * n + r * np + t] = val[0];
                        cols_r[col * n + r * np + t] = val[1];
                    }
                }
            } else {
                let mut sh = Sharp3StateF64::default();
                sh.hist[0] = feat_subs[np - 1];
                sh.hist[1] = feat_subs[(np + np - 2) % np];
                for t in 0..np {
                    let val = sh.step_stereo(feat_subs[t], plan.sharp3_table);
                    for r in 0..num_periods {
                        cols_l[col * n + r * np + t] = val[0];
                        cols_r[col * n + r * np + t] = val[1];
                    }
                }
            }
        }
    }

    SonaV5BasisMatrix {
        dim,
        num_frames: n,
        tier: cfg.tier,
        mono_4lane: plan.mono_4lane,
        cols_l,
        cols_r,
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use crate::solver::eval::eval_v5_model_forward;
    use crate::solver::model::SparseErTapF64;

    use super::*;

    #[test]
    fn test_varpro_basis_and_t_reflections_match_v5_forward_to_1e12() {
        let sr = 48_000.0;
        let n = 512;
        let mut model = SonaV5ModelF64::new(sr);
        model.g_di_lr = [0.18, -0.14];
        model.strips[0].w_in_mid = [0.6, 0.4, 0.3, 0.2];
        model.strips[0].w_in_side = [0.2, -0.15, 0.1, 0.05];
        model.strips[0].stages_s[0].drive = [1.8, 1.2, 0.9, 1.5];
        model.strips[0].stages_s[0].lin_mix = [0.2, 0.4, 0.5, 0.3];
        model.strips[0].stages_l[4].log2_fc_hz = [
            240.0_f64.log2(),
            780.0_f64.log2(),
            1_900.0_f64.log2(),
            4_200.0_f64.log2(),
        ];
        model.strips[0].stages_l[4].k = [0.25, 0.35, 0.45, 0.55];
        model.strips[0].stages_l[4].c_u = [1.0; 4];
        model.strips[0].stages_l[4].c_bp = [-0.5, -0.7, -0.9, -1.1];
        model.strips[0].post_s3_b_modal = [1.25, 0.8, 1.5, 1.0, 0.9, 1.1, 1.3, 0.75];
        model.strips[0].w_ro_lr[0][0] = 0.25;
        model.strips[0].w_ro_lr[0][8] = 0.31;
        model.strips[0].w_ro_lr[0][16] = 0.55;
        model.strips[0].w_ro_lr[0][25] = -0.18;
        model.strips[0].w_ro_lr[1][4] = -0.22;
        model.strips[0].w_ro_lr[1][13] = 0.27;
        model.strips[0].w_ro_lr[1][16] = 0.48;
        model.strips[0].w_ro_lr[1][26] = 0.15;

        model.strips[1].w_in_mid = [0.3, 0.2, 0.15, 0.1];
        model.strips[1].w_hwy_mid = [0.45, -0.25, 0.30, 0.15];
        model.strips[1].w_hwy_side = [0.15, 0.10, -0.12, 0.08];
        model.strips[1].w_ro_lr[0][16] = 0.22;
        model.strips[1].w_ro_lr[1][20] = -0.19;

        model.t_reflections[0] = SparseErTapF64 {
            delay_samples_48k: 64.375,
            gain_l: 0.22,
            gain_r: -0.18,
            damp_log2_fc_hz: 4_000.0_f64.log2(),
        };
        model.t_reflections[1] = SparseErTapF64 {
            delay_samples_48k: 13.75,
            gain_l: -0.11,
            gain_r: 0.14,
            damp_log2_fc_hz: 0.0,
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
            for pss_opt in [None, Some(256_usize)] {
                let (sig_l, sig_r) = if pss_opt.is_some() {
                    let per_l: Vec<f64> = (0..256)
                        .map(|i| {
                            let ph = TAU * (i as f64) / 256.0;
                            0.4 * (3.0 * ph).sin() + 0.15 * (7.0 * ph).cos()
                        })
                        .collect();
                    let per_r: Vec<f64> = (0..256)
                        .map(|i| {
                            let ph = TAU * (i as f64) / 256.0;
                            0.35 * (5.0 * ph).cos() - 0.18 * (9.0 * ph).sin()
                        })
                        .collect();
                    (
                        [per_l.as_slice(), per_l.as_slice()].concat(),
                        [per_r.as_slice(), per_r.as_slice()].concat(),
                    )
                } else {
                    (in_l.clone(), in_r.clone())
                };
                let cfg = SonaV5EvalConfig {
                    tier: Tier::Full,
                    sample_rate_hz: sr,
                    oversample_factor: os,
                    pss_period_frames: pss_opt,
                    ..SonaV5EvalConfig::default()
                };
                let fwd = eval_v5_model_forward(&model, &sig_l, &sig_r, &cfg).unwrap();
                let phi = extract_v5_basis_matrix_1x(&model, &sig_l, &sig_r, &cfg).unwrap();
                let psi = filter_basis_by_t_reflections(&phi, &model, &cfg);
                let (out_l, out_r) = psi.contract_model_readout(&model);
                let mut max_err = 0.0_f64;
                for i in 0..n {
                    max_err = max_err
                        .max((out_l[i] - fwd.out_l[i]).abs())
                        .max((out_r[i] - fwd.out_r[i]).abs());
                }
                assert!(
                    max_err < 1.0e-12,
                    "os={os}x pss={pss_opt:?} Strip-Highway basis+T_refl linearity mismatch: max_err={max_err:.3e}"
                );
            }
        }
    }
}
