//! True-stereo Pass-3 VarPro feature matrix assembly across `Op-N[Pre]`, `1×` Lite and
//! `1×`/`2×` `Full..Ultra` causal core cascades, FIR taps, ZOH-rescaled `ro_pole_48k`, and
//! `tank_dry_mix * I + Op-T` filtering (`ref[train.pipeline.nested-varpro-schur]`).

pub(crate) mod fir_basis;
mod helpers;

use dnam_kernels::CORE_OS_LIVE_LATENCY_1X;

use crate::control::stability::MAX_RO_POLE_48K_F64;
use crate::error::TrainError;
use crate::runner::TrainRunner;

use super::super::model::cascade::{
    CascadeCrossbarSpec, downsample_lane_2x_f64, run_causal_core_cascade_with_crossbar,
    upsample_stereo_2x_f64,
};
use super::super::model::{NUM_FIR_TAPS_ULTRA, SonaModelF64};
use super::super::pass2_opt::crossbar::eval_crossbar_forward_at_rate;
use super::super::pass2_opt::op_t_quad::has_wet_op_t_output;
use super::super::pass2_opt::sensory::eval_sensory_quad_and_adjoint;
use super::super::pass2_opt::{eval_kautz_bank_stereo_v4_and_adjoint, eval_op_n_pre_and_adjoint};

use fir_basis::{HostFirLinearBasis, tier_prep_len};
use helpers::{FirTierBases, OpTSeriesPlan, TierColTarget};
pub(super) use helpers::{
    apply_op_t_series_channel_bank, eval_highpass_pole, unpack_weights_into_prefix,
};

/// Shared conjugate Kautz pair capacity per tier `[Lite, Full, Pro, Ultra]`.
pub(super) const TIER_KAUTZ_CAPS: [usize; 4] = [8, 12, 24, 32];
const _: () = assert!(TIER_KAUTZ_CAPS[0] == 8 && TIER_KAUTZ_CAPS[3] == 32);

/// Returns `true` when any upper-tier transport quad (`Full..Ultra`, indices `1..4`) has wet
/// `Op-T` output so lower tiers (`0..ti`) differ from Ultra's `4`-quad feature matrix.
#[inline]
pub(super) fn has_upper_tier_wet_op_t(model: &SonaModelF64) -> bool {
    model.transport_quads[1..].iter().any(has_wet_op_t_output)
}

/// Returns `true` when any transport quad strictly above `ti` (`(ti + 1)..4`) has wet `Op-T`.
#[inline]
pub(super) fn has_higher_tier_wet_op_t(model: &SonaModelF64, ti: usize) -> bool {
    ti < 3
        && model.transport_quads[(ti + 1)..]
            .iter()
            .any(has_wet_op_t_output)
}

/// True-stereo column-major post-warmup feature matrices and target vectors for Pass-3 VarPro.
#[derive(Clone)]
pub(super) struct StereoFeatureSet {
    pub dims: [usize; 4],
    pub active_fir_taps: usize,
    pub pc_gain: [f64; 2],
    pub raw_l_col0: Vec<f64>,
    pub raw_r_col0: Vec<f64>,
    pub raw_l_2x: Option<Vec<f64>>,
    pub raw_r_2x: Option<Vec<f64>>,
    pub feats_l_post: Vec<f32>,
    pub feats_r_post: Vec<f32>,
    pub tgts_l_post: Vec<f32>,
    pub tgts_r_post: Vec<f32>,
    /// Post-warmup targets with tier-specific `Lite/Full/Pro` Kautz counts `[8, 12, 24]` subtracted.
    pub tier_tgts_l_prefix: [Vec<f32>; 3],
    pub tier_tgts_r_prefix: [Vec<f32>; 3],
    /// Tier-specific `[Lite, Full, Pro]` feature matrices when upper-tier `Op-T` quads have wet
    /// output (`active_opt = ti + 1 < 4`), ensuring exact feature/target `Op-T` parity per tier.
    pub tier_opt_feats_post: [Option<(Vec<f32>, Vec<f32>)>; 3],
}

impl StereoFeatureSet {
    #[inline]
    pub(super) fn tier_tgts_l(&self, ti: usize) -> &[f32] {
        if ti < 3 {
            &self.tier_tgts_l_prefix[ti]
        } else {
            &self.tgts_l_post
        }
    }

    #[inline]
    pub(super) fn tier_tgts_r(&self, ti: usize) -> &[f32] {
        if ti < 3 {
            &self.tier_tgts_r_prefix[ti]
        } else {
            &self.tgts_r_post
        }
    }
}

fn subtract_modal_contributions_per_tier(
    model: &SonaModelF64,
    plan: &mut OpTSeriesPlan,
    pre_conv_l: &[f64],
    pre_conv_r: &[f64],
    target_l: &[f64],
    target_r: &[f64],
) -> ([Vec<f64>; 4], [Vec<f64>; 4]) {
    let n = pre_conv_l
        .len()
        .min(pre_conv_r.len())
        .min(target_l.len())
        .min(target_r.len());
    let active_k = model.active_kautz_pairs.min(model.kautz.len());
    if active_k == 0 {
        let base_l = target_l[..n].to_vec();
        let base_r = target_r[..n].to_vec();
        return (
            core::array::from_fn(|_| base_l.clone()),
            core::array::from_fn(|_| base_r.clone()),
        );
    }

    let mut raw_l = [
        vec![0.0_f64; n],
        vec![0.0_f64; n],
        vec![0.0_f64; n],
        vec![0.0_f64; n],
    ];
    let mut raw_r = [
        vec![0.0_f64; n],
        vec![0.0_f64; n],
        vec![0.0_f64; n],
        vec![0.0_f64; n],
    ];
    let mut prev_cap = 0_usize;
    for ti in 0..4 {
        let cur_cap = active_k.min(TIER_KAUTZ_CAPS[ti]);
        if ti > 0 {
            let (lo_l, hi_l) = raw_l.split_at_mut(ti);
            hi_l[0].copy_from_slice(&lo_l[ti - 1]);
            let (lo_r, hi_r) = raw_r.split_at_mut(ti);
            hi_r[0].copy_from_slice(&lo_r[ti - 1]);
        }
        if cur_cap > prev_cap {
            let (dl, dr, _) = eval_kautz_bank_stereo_v4_and_adjoint(
                &pre_conv_l[..n],
                &pre_conv_r[..n],
                &model.kautz[prev_cap..cur_cap],
                model.sample_rate_hz,
                None,
                None,
            );
            for t in 0..n {
                raw_l[ti][t] += dl[t];
                raw_r[ti][t] += dr[t];
            }
            prev_cap = cur_cap;
        }
    }

    let mut adj_l: [Vec<f64>; 4] = core::array::from_fn(|_| target_l[..n].to_vec());
    let mut adj_r: [Vec<f64>; 4] = core::array::from_fn(|_| target_r[..n].to_vec());
    let caps = TIER_KAUTZ_CAPS.map(|c| active_k.min(c));
    let mut last_eff: Option<(Vec<f64>, Vec<f64>)> = None;
    for ti in 0..4 {
        let active_opt = ti + 1;
        if ti == 0 || caps[ti] != caps[ti - 1] {
            last_eff = Some(plan.eval_stereo_bank(&raw_l[ti], &raw_r[ti], active_opt));
        } else if has_wet_op_t_output(&model.transport_quads[ti])
            && let Some((ref mut eff_l, ref mut eff_r)) = last_eff
        {
            plan.add_stereo_quad_wet(ti, &raw_l[ti], &raw_r[ti], eff_l, eff_r);
        }
        if let Some((ref eff_l, ref eff_r)) = last_eff {
            for t in 0..n {
                adj_l[ti][t] -= eff_l[t];
                adj_r[ti][t] -= eff_r[t];
            }
        }
    }
    (adj_l, adj_r)
}

pub(super) fn build_pre_conv_bus(
    model: &SonaModelF64,
    u_l: &[f64],
    u_r: &[f64],
    cascade_feats: &[[f32; 4]],
    active_quads: usize,
    rho_core: f64,
    is_2x: bool,
) -> (Vec<f64>, Vec<f64>) {
    let n_sub = u_l.len().min(u_r.len());
    let (pc_l, pc_r) = (model.pre_conv_u_gain[0], model.pre_conv_u_gain[1]);
    let (hp_gain_l, hp_gain_r) = (model.pre_conv_hp_gain[0], model.pre_conv_hp_gain[1]);
    let ro_core = if model.ro_pole_48k > 0.0 && model.ro_pole_48k.is_finite() {
        model
            .ro_pole_48k
            .powf(rho_core)
            .clamp(0.0, MAX_RO_POLE_48K_F64)
    } else {
        0.0
    };
    let hp_l = eval_highpass_pole(&u_l[..n_sub], ro_core);
    let hp_r = eval_highpass_pole(&u_r[..n_sub], ro_core);
    let mut pre_l = vec![0.0_f64; n_sub];
    let mut pre_r = vec![0.0_f64; n_sub];
    let active_lanes = (active_quads * 4).min(40);
    for t in 0..n_sub {
        let mut bus_l = pc_l * u_l[t] + hp_gain_l * hp_l[t];
        let mut bus_r = pc_r * u_r[t] + hp_gain_r * hp_r[t];
        for l in 0..active_lanes {
            let r = &model.w_ro[l];
            if r[0] == 0.0
                && r[1] == 0.0
                && r[2] == 0.0
                && r[3] == 0.0
                && r[4] == 0.0
                && r[5] == 0.0
            {
                continue;
            }
            let q = l / 4;
            let k = l % 4;
            let fbase = (q * n_sub + t) * 6;
            let v_eff_l = f64::from(cascade_feats[fbase][k]);
            let v_eff_r = f64::from(cascade_feats[fbase + 1][k]);
            let odd_l = f64::from(cascade_feats[fbase + 2][k]);
            let odd_r = f64::from(cascade_feats[fbase + 3][k]);
            let even_l = f64::from(cascade_feats[fbase + 4][k]);
            let even_r = f64::from(cascade_feats[fbase + 5][k]);
            bus_l += r[0] * odd_l + r[2] * even_l + r[4] * v_eff_l;
            bus_r += r[1] * odd_r + r[3] * even_r + r[5] * v_eff_r;
        }
        pre_l[t] = bus_l;
        pre_r[t] = bus_r;
    }
    if is_2x {
        (
            downsample_lane_2x_f64(&pre_l),
            downsample_lane_2x_f64(&pre_r),
        )
    } else {
        (pre_l, pre_r)
    }
}

struct ExtractChannelSpec<'a> {
    ux_base: &'a [f64],
    pre_conv_chan: &'a [f64],
    cascade_feats: &'a [[f32; 4]],
    cascade_frames: usize,
    is_2x: bool,
    is_right: bool,
    tier_dims: [usize; 4],
    need_prefix_tiers: [bool; 3],
    w: usize,
    active_taps: usize,
    options: super::Pass3VarProOptions,
    fir_bases: &'a FirTierBases<'a>,
}

fn extract_channel_all_tiers(
    plan: &mut OpTSeriesPlan,
    spec: &ExtractChannelSpec<'_>,
) -> (Vec<f32>, [Option<Vec<f32>>; 3]) {
    let n = spec.ux_base.len();
    let m = n - spec.w;
    let mut ultra_mat = if spec.tier_dims[3] > 0 {
        vec![0.0_f32; spec.tier_dims[3] * m]
    } else {
        Vec::new()
    };
    let mut prefix_mats: [Option<Vec<f32>>; 3] = core::array::from_fn(|ti| {
        (spec.tier_dims[ti] > 0
            && (ti == 0 && spec.tier_dims[3] == 0 || spec.need_prefix_tiers[ti]))
            .then(|| vec![0.0_f32; spec.tier_dims[ti] * m])
    });

    {
        let [m0, m1, m2] = &mut prefix_mats;
        let mut tier_slices: [Option<&mut [f32]>; 4] = [
            m0.as_deref_mut(),
            m1.as_deref_mut(),
            m2.as_deref_mut(),
            (spec.tier_dims[3] > 0).then_some(ultra_mat.as_mut_slice()),
        ];
        let mut dst_tiers = TierColTarget {
            is_right: spec.is_right,
            tier_dims: spec.tier_dims,
            tier_mats: &mut tier_slices,
            w: spec.w,
        };

        if !spec.options.suppress_direct_s2_linear {
            plan.eval_col_into_tiers(spec.ux_base, 0, &mut dst_tiers);
        }
        // Col 1 is populated cleanly during `ro_pole_48k` joint sweep unless suppressed.

        let lite_fir = spec.active_taps.min(32);
        let full_fir = spec.active_taps.saturating_sub(32).min(16);
        let pro_fir = spec.active_taps.saturating_sub(48).min(48);
        let ultra_fir = spec.active_taps.saturating_sub(96).min(32);
        let tier_defs = [
            (0..16_usize, 0..lite_fir),
            (16..24_usize, 32..(32 + full_fir)),
            (24..32_usize, 48..(48 + pro_fir)),
            (32..40_usize, 96..(96 + ultra_fir)),
        ];

        let pre_quad = if spec.active_taps > 0 {
            plan.eval_channel_per_quad_on_signal(spec.pre_conv_chan, spec.is_right)
        } else {
            [None, None, None, None]
        };

        let mut s2x_buf = if spec.is_2x {
            vec![0.0_f64; spec.cascade_frames]
        } else {
            Vec::new()
        };
        let mut raw_sig_buf = vec![0.0_f64; n];
        let mut col = 2_usize;
        let lr_off = usize::from(spec.is_right);

        for (ti_block, (lane_range, fir_range)) in tier_defs.into_iter().enumerate() {
            if ti_block > 0 && spec.tier_dims[3] == 0 {
                break;
            }
            for l in lane_range {
                if l < 64 && (spec.options.suppress_post_core_lane_mask & (1_u64 << l)) != 0 {
                    col += 3;
                    continue;
                }
                let q = l / 4;
                let k = l % 4;
                for sub_off in [2_usize, 4_usize, 0_usize] {
                    if spec.is_2x {
                        let mut any_nz = false;
                        for (t, dst) in s2x_buf.iter_mut().enumerate() {
                            let val = f64::from(
                                spec.cascade_feats
                                    [(q * spec.cascade_frames + t) * 6 + sub_off + lr_off][k],
                            );
                            *dst = val;
                            any_nz |= val != 0.0;
                        }
                        if any_nz {
                            let dec = downsample_lane_2x_f64(&s2x_buf);
                            plan.eval_col_into_tiers(&dec, col, &mut dst_tiers);
                        }
                    } else {
                        let mut any_nz = false;
                        for (t, dst) in raw_sig_buf.iter_mut().enumerate() {
                            let val = f64::from(
                                spec.cascade_feats[(q * n + t) * 6 + sub_off + lr_off][k],
                            );
                            *dst = val;
                            any_nz |= val != 0.0;
                        }
                        if any_nz {
                            plan.eval_col_into_tiers(&raw_sig_buf, col, &mut dst_tiers);
                        }
                    }
                    col += 1;
                }
            }
            col = plan.fill_fir_taps_into_tiers(
                spec.pre_conv_chan,
                &pre_quad,
                fir_range,
                col,
                &mut dst_tiers,
                spec.fir_bases,
            );
        }
    }
    (ultra_mat, prefix_mats)
}

struct StereoExtractBase<'a> {
    ux_l: &'a [f64],
    ux_r: &'a [f64],
    pre_l: &'a [f64],
    pre_r: &'a [f64],
    cascade_feats: &'a [[f32; 4]],
    cascade_frames: usize,
    is_2x: bool,
    tier_dims: [usize; 4],
    w: usize,
    active_taps: usize,
    options: super::Pass3VarProOptions,
}

struct ExtractedStereoTiers {
    feats_l_post: Vec<f32>,
    feats_r_post: Vec<f32>,
    tier_opt_feats_post: [Option<(Vec<f32>, Vec<f32>)>; 3],
}

fn extract_stereo_all_tier_matrices(
    model: &SonaModelF64,
    plan: &mut OpTSeriesPlan,
    base: &StereoExtractBase<'_>,
) -> ExtractedStereoTiers {
    let need_prefix_tiers = [
        has_higher_tier_wet_op_t(model, 0),
        has_higher_tier_wet_op_t(model, 1),
        has_higher_tier_wet_op_t(model, 2),
    ];
    let ultra_basis =
        HostFirLinearBasis::new(model.sample_rate_hz, tier_prep_len(3, base.active_taps));
    let prefix_bases: [Option<HostFirLinearBasis>; 3] = core::array::from_fn(|ti| {
        (base.active_taps > 0
            && !ultra_basis.is_native_48k()
            && (need_prefix_tiers[ti] || model.prefix_override_needed[ti]))
            .then(|| {
                HostFirLinearBasis::new(model.sample_rate_hz, tier_prep_len(ti, base.active_taps))
            })
    });
    let fir_bases = FirTierBases {
        ultra: &ultra_basis,
        prefixes: &prefix_bases,
    };
    let (fl, [pl0, pl1, pl2]) = extract_channel_all_tiers(
        plan,
        &ExtractChannelSpec {
            ux_base: base.ux_l,
            pre_conv_chan: base.pre_l,
            cascade_feats: base.cascade_feats,
            cascade_frames: base.cascade_frames,
            is_2x: base.is_2x,
            is_right: false,
            tier_dims: base.tier_dims,
            need_prefix_tiers,
            w: base.w,
            active_taps: base.active_taps,
            options: base.options,
            fir_bases: &fir_bases,
        },
    );
    let (fr, [pr0, pr1, pr2]) = extract_channel_all_tiers(
        plan,
        &ExtractChannelSpec {
            ux_base: base.ux_r,
            pre_conv_chan: base.pre_r,
            cascade_feats: base.cascade_feats,
            cascade_frames: base.cascade_frames,
            is_2x: base.is_2x,
            is_right: true,
            tier_dims: base.tier_dims,
            need_prefix_tiers,
            w: base.w,
            active_taps: base.active_taps,
            options: base.options,
            fir_bases: &fir_bases,
        },
    );
    let tier_opt_feats_post = [pl0.zip(pr0), pl1.zip(pr1), pl2.zip(pr2)];
    ExtractedStereoTiers {
        feats_l_post: fl,
        feats_r_post: fr,
        tier_opt_feats_post,
    }
}

/// Evaluates the shared `1x` Pass-3 front-end (`SensoryQuad` -> `Op-N[Pre]`) returning
/// `(u_sense_l, u_sense_r, ux_l, ux_r)`.
pub(super) fn eval_pass3_frontend_1x(
    model: &SonaModelF64,
    in_l: &[f64],
    in_r: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = in_l.len().min(in_r.len());
    let (u_sense_l, u_sense_r, _) =
        eval_sensory_quad_and_adjoint(model, &in_l[..n], &in_r[..n], None, None);
    let (ux_l, _) = eval_op_n_pre_and_adjoint(
        &u_sense_l,
        model.op_n_pre_gamma_bc,
        model.op_n_pre_zoh_hold_depth,
        model.op_n_pre_beta_q,
        model.sample_rate_hz,
        None,
        None,
    );
    let (ux_r, _) = eval_op_n_pre_and_adjoint(
        &u_sense_r,
        model.op_n_pre_gamma_bc,
        model.op_n_pre_zoh_hold_depth,
        model.op_n_pre_beta_q,
        model.sample_rate_hz,
        None,
        None,
    );
    (u_sense_l, u_sense_r, ux_l, ux_r)
}

pub(super) fn build_pass3_feature_sets(
    runner: &TrainRunner,
    model: &mut SonaModelF64,
    pairs: &super::super::model::StereoTrainingPairs<'_>,
    w: usize,
    options: super::Pass3VarProOptions,
) -> Result<StereoFeatureSet, TrainError> {
    let (in_l, in_r, target_l, target_r) = (pairs.in_l, pairs.in_r, pairs.target_l, pairs.target_r);
    let n = in_l
        .len()
        .min(in_r.len())
        .min(target_l.len())
        .min(target_r.len());
    let active_taps = model.active_fir_taps.min(NUM_FIR_TAPS_ULTRA);
    let snap_pc_fp16 = |v: f64| -> f64 {
        let clamped = if v.is_finite() {
            v.clamp(-8.0, 8.0)
        } else {
            0.0
        };
        let s = f64::from(dnam_kernels::fp16_to_f32(dnam_kernels::f32_to_fp16(
            clamped as f32,
        )));
        if s == 0.0 { 0.0 } else { s }
    };
    let default_pc = |v: f64| -> f64 {
        if v.is_finite() && v.abs() >= 1.0e-6 {
            snap_pc_fp16(v)
        } else {
            1.0
        }
    };
    let any_w_ro_pre = model
        .w_ro
        .iter()
        .any(|r| r[0..6].iter().any(|&v| v.abs() >= 1.0e-6));
    let pc_gain = if any_w_ro_pre {
        [
            snap_pc_fp16(model.pre_conv_u_gain[0]),
            snap_pc_fp16(model.pre_conv_u_gain[1]),
        ]
    } else if active_taps > 0 || model.active_kautz_pairs > 0 {
        [
            default_pc(model.pre_conv_u_gain[0]),
            default_pc(model.pre_conv_u_gain[1]),
        ]
    } else {
        [0.0, 0.0]
    };
    model.pre_conv_u_gain = pc_gain;
    model.pre_conv_hp_gain = [
        snap_pc_fp16(model.pre_conv_hp_gain[0]),
        snap_pc_fp16(model.pre_conv_hp_gain[1]),
    ];

    let os2x = model.sample_rate_hz <= 192_000.0;
    let os_lat = if os2x { CORE_OS_LIVE_LATENCY_1X } else { 0 };
    let n_eff = n + os_lat;
    let w_eff = w + os_lat;
    let mut in_pad_l = Vec::with_capacity(n_eff);
    in_pad_l.extend_from_slice(&in_l[..n]);
    in_pad_l.resize(n_eff, 0.0);
    let mut in_pad_r = Vec::with_capacity(n_eff);
    in_pad_r.extend_from_slice(&in_r[..n]);
    in_pad_r.resize(n_eff, 0.0);
    let mut tgt_pad_l = Vec::with_capacity(n_eff);
    tgt_pad_l.resize(os_lat, 0.0);
    tgt_pad_l.extend_from_slice(&target_l[..n]);
    let mut tgt_pad_r = Vec::with_capacity(n_eff);
    tgt_pad_r.resize(os_lat, 0.0);
    tgt_pad_r.extend_from_slice(&target_r[..n]);

    let (_u_sense_l, _u_sense_r, ux_l, ux_r) = eval_pass3_frontend_1x(model, &in_pad_l, &in_pad_r);

    let lite_fir = active_taps.min(32);
    let full_fir = active_taps.saturating_sub(32).min(16);
    let pro_fir = active_taps.saturating_sub(48).min(48);
    let ultra_fir = active_taps.saturating_sub(96).min(32);
    let d_lite = 2 + 16 * 3 + lite_fir;
    let d_full = d_lite + 8 * 3 + full_fir;
    let d_pro = d_full + 8 * 3 + pro_fir;
    let d_ultra = d_pro + 8 * 3 + ultra_fir;
    let dims = [d_lite, d_full, d_pro, d_ultra];

    let tgts_post_fn = |adj: &[f64]| {
        adj[w_eff..n_eff]
            .iter()
            .map(|&v| v as f32)
            .collect::<Vec<f32>>()
    };
    let rho_1x = 48_000.0 / model.sample_rate_hz.max(8_000.0);
    let skip_cascade = options.suppress_post_core_lane_mask == u64::MAX
        && model.w_ro.iter().all(|r| r[0..6].iter().all(|&v| v == 0.0));

    let mut opt_plan = OpTSeriesPlan::new(model, n_eff);
    let (
        raw_l_col0,
        raw_r_col0,
        raw_l_2x,
        raw_r_2x,
        feats_l_post,
        feats_r_post,
        tier_opt_feats_post,
        adj_tgt_l,
        adj_tgt_r,
    ) = if os2x {
        let (up_l, up_r) = upsample_stereo_2x_f64(&ux_l, &ux_r);
        let dec_ux_l = downsample_lane_2x_f64(&up_l);
        let dec_ux_r = downsample_lane_2x_f64(&up_r);
        let rho_2x = 0.5 * rho_1x;
        let cas_2x_feats = if skip_cascade {
            Vec::new()
        } else {
            let sr_2x = 2.0 * model.sample_rate_hz.max(8_000.0);
            let cb_2x = eval_crossbar_forward_at_rate(model, &up_l, &up_r, 10, true, sr_2x);
            run_causal_core_cascade_with_crossbar(
                runner,
                model,
                &up_l,
                &up_r,
                CascadeCrossbarSpec {
                    active_quads: 10,
                    rho_core: rho_2x,
                    write_checkpoints: false,
                    crossbar_add: cb_2x
                        .active
                        .then_some((cb_2x.cb_add_l.as_slice(), cb_2x.cb_add_r.as_slice())),
                },
            )?
            .feature_outputs
        };
        let (pre_2x_l, pre_2x_r) =
            build_pre_conv_bus(model, &up_l, &up_r, &cas_2x_feats, 10, rho_2x, true);
        let (adj_tgt_l, adj_tgt_r) = subtract_modal_contributions_per_tier(
            model,
            &mut opt_plan,
            &pre_2x_l,
            &pre_2x_r,
            &tgt_pad_l,
            &tgt_pad_r,
        );
        let upper_base = StereoExtractBase {
            ux_l: &dec_ux_l,
            ux_r: &dec_ux_r,
            pre_l: &pre_2x_l,
            pre_r: &pre_2x_r,
            cascade_feats: &cas_2x_feats,
            cascade_frames: 2 * n_eff,
            is_2x: true,
            tier_dims: dims,
            w: w_eff,
            active_taps,
            options,
        };
        let ExtractedStereoTiers {
            feats_l_post,
            feats_r_post,
            tier_opt_feats_post,
        } = extract_stereo_all_tier_matrices(model, &mut opt_plan, &upper_base);
        (
            dec_ux_l,
            dec_ux_r,
            Some(up_l),
            Some(up_r),
            feats_l_post,
            feats_r_post,
            tier_opt_feats_post,
            adj_tgt_l,
            adj_tgt_r,
        )
    } else {
        let cas_1x_feats = if skip_cascade {
            Vec::new()
        } else {
            let sr_1x = model.sample_rate_hz.max(8_000.0);
            let cb_1x = eval_crossbar_forward_at_rate(model, &ux_l, &ux_r, 10, true, sr_1x);
            run_causal_core_cascade_with_crossbar(
                runner,
                model,
                &ux_l,
                &ux_r,
                CascadeCrossbarSpec {
                    active_quads: 10,
                    rho_core: rho_1x,
                    write_checkpoints: false,
                    crossbar_add: cb_1x
                        .active
                        .then_some((cb_1x.cb_add_l.as_slice(), cb_1x.cb_add_r.as_slice())),
                },
            )?
            .feature_outputs
        };
        let (pre_1x_l, pre_1x_r) =
            build_pre_conv_bus(model, &ux_l, &ux_r, &cas_1x_feats, 10, rho_1x, false);
        let (adj_tgt_l, adj_tgt_r) = subtract_modal_contributions_per_tier(
            model,
            &mut opt_plan,
            &pre_1x_l,
            &pre_1x_r,
            &tgt_pad_l,
            &tgt_pad_r,
        );
        let upper_base = StereoExtractBase {
            ux_l: &ux_l,
            ux_r: &ux_r,
            pre_l: &pre_1x_l,
            pre_r: &pre_1x_r,
            cascade_feats: &cas_1x_feats,
            cascade_frames: n_eff,
            is_2x: false,
            tier_dims: dims,
            w: w_eff,
            active_taps,
            options,
        };
        let ExtractedStereoTiers {
            feats_l_post,
            feats_r_post,
            tier_opt_feats_post,
        } = extract_stereo_all_tier_matrices(model, &mut opt_plan, &upper_base);
        (
            ux_l,
            ux_r,
            None,
            None,
            feats_l_post,
            feats_r_post,
            tier_opt_feats_post,
            adj_tgt_l,
            adj_tgt_r,
        )
    };

    Ok(StereoFeatureSet {
        dims,
        active_fir_taps: active_taps,
        pc_gain,
        raw_l_col0,
        raw_r_col0,
        raw_l_2x,
        raw_r_2x,
        feats_l_post,
        feats_r_post,
        tgts_l_post: tgts_post_fn(&adj_tgt_l[3]),
        tgts_r_post: tgts_post_fn(&adj_tgt_r[3]),
        tier_tgts_l_prefix: [
            tgts_post_fn(&adj_tgt_l[0]),
            tgts_post_fn(&adj_tgt_l[1]),
            tgts_post_fn(&adj_tgt_l[2]),
        ],
        tier_tgts_r_prefix: [
            tgts_post_fn(&adj_tgt_r[0]),
            tgts_post_fn(&adj_tgt_r[1]),
            tgts_post_fn(&adj_tgt_r[2]),
        ],
        tier_opt_feats_post,
    })
}
