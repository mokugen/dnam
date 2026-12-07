#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! Readout-preserving spectral control bus hybrid builder (`ADR-0029` Pillar 5).
//!
//! Preserves `base`'s converged nonlinear `CoreQuad`s, non-bus `w_ro`, and `tier_overrides`,
//! installs the 4 `pre_conv` spectral bus lanes (`+48, +48, +48, -24`, `adaa_drive = 1/32`) on
//! quiet unanchored `Arena 0` lanes, zeroes unmodulated `pre_conv_*` / `direct_s2_u_gain`
//! (and optionally `direct_s2_hp_gain`), and solves a per-tier ridge-regularized linear system
//! over `fir_l/r[..tier_fir]` and `kautz` residues `c_re/c_im[..tier_kautz]` so every tier
//! (`Lite..Ultra`) matches `base`'s exact pre-tank linear + modal contribution.

use core::f64::consts::PI;

use dnam_engine::schema::DnamError;
use dnam_train::solver::pass2_opt::eval::eval_model_pass2_audio_with_checkpoints;
use dnam_train::{
    HostFirLinearBasis, KautzPairF64, NUM_FIR_TAPS_ULTRA, NUM_KAUTZ_PAIRS_ULTRA, SonaModelF64,
    StereoTrainingPairs, TierReadoutPrefixF64, TrainRunner, assemble_ozaki_normal_equations,
    eval_kautz_modal_and_adjoint, solve_uplo_adaptive_ridge, uplo_u_index,
};
use dnam_vm::Tier;

use super::builder::{
    clear_lane_interblock_and_mod_links, compute_bus_svf_g, configure_single_bus_lane, map_err,
};

const TIER_QUADS: [usize; 4] = [4, 6, 8, 10];
const TIER_FIR_TAPS: [usize; 4] = [
    Tier::Lite.early_fir_taps(),
    Tier::Full.early_fir_taps(),
    Tier::Pro.early_fir_taps(),
    Tier::Ultra.early_fir_taps(),
];
const TIER_KAUTZ_PAIRS: [usize; 4] = [8, 12, 24, NUM_KAUTZ_PAIRS_ULTRA];

const PRESERVED_HYBRID_RIDGE: f64 = 1.0e-9;
const FIR_TAP_MAX_ABS: f64 = 15.5;
const KAUTZ_RESIDUE_MAX_ABS: f64 = 7.5;
const KAUTZ_R_MIN: f64 = 0.25;
const KAUTZ_R_ZOH_PRE_MAX: f64 = 0.9985;
const KAUTZ_R_MAX: f64 = 0.9995;
const KAUTZ_THETA_ZOH_MIN: f64 = 1.0e-4;
const KAUTZ_THETA_MAX: f64 = PI - 1.0e-4;
const KAUTZ_OMR2_MIN: f64 = 1.0e-7;
const MIN_SOLVE_FRAMES: usize = 32;

const _: () = assert!(
    TIER_QUADS[0] == 4
        && TIER_QUADS[3] == 10
        && TIER_FIR_TAPS[0] == 32
        && TIER_FIR_TAPS[3] == NUM_FIR_TAPS_ULTRA
        && TIER_KAUTZ_PAIRS[0] == 8
        && TIER_KAUTZ_PAIRS[3] == NUM_KAUTZ_PAIRS_ULTRA
        && PRESERVED_HYBRID_RIDGE > 0.0
        && FIR_TAP_MAX_ABS < 16.0
        && KAUTZ_RESIDUE_MAX_ABS < 8.0
);

fn select_quietest_lane_across_tiers(
    model: &SonaModelF64,
    q: usize,
    excluded_mask: Option<&[bool; 16]>,
) -> usize {
    let mut best_unmasked_l = None;
    let mut best_unmasked_score = f64::INFINITY;
    let mut best_any_l = 3_usize;
    let mut best_any_score = f64::INFINITY;
    for l in (0..4).rev() {
        let lane_idx = q * 4 + l;
        let mut w_sum: f64 = model.w_ro[lane_idx].iter().map(|v| v.abs()).sum();
        for ov in model.tier_overrides.iter().flatten() {
            w_sum += ov.w_ro[lane_idx].iter().map(|v| v.abs()).sum::<f64>();
        }
        let score = model.core_quads[q].adaa_drive[l].abs()
            + model.core_quads[q].wavefolder_mix[l].abs()
            + model.core_quads[q].lru_kappa[l].abs()
            + w_sum;
        if score < best_any_score {
            best_any_score = score;
            best_any_l = l;
        }
        let is_excluded = excluded_mask.is_some_and(|m| m[lane_idx]);
        if !is_excluded && score < best_unmasked_score {
            best_unmasked_score = score;
            best_unmasked_l = Some(l);
        }
    }
    best_unmasked_l.unwrap_or(best_any_l)
}

fn snapshot_prefix_from_model(model: &SonaModelF64) -> TierReadoutPrefixF64 {
    let mut pfx = TierReadoutPrefixF64 {
        pre_conv_u_gain: model.pre_conv_u_gain,
        pre_conv_hp_gain: model.pre_conv_hp_gain,
        direct_s2_u_gain: model.direct_s2_u_gain,
        direct_s2_hp_gain: model.direct_s2_hp_gain,
        w_ro: model.w_ro,
        fir_l: model.fir_l,
        fir_r: model.fir_r,
        ..TierReadoutPrefixF64::default()
    };
    for (k, kp) in model.kautz.iter().enumerate() {
        pfx.kautz_b_gamma[k] = kp.b_gamma;
        pfx.kautz_c_re_l[k] = kp.c_re_l;
        pfx.kautz_c_im_l[k] = kp.c_im_l;
        pfx.kautz_c_re_r[k] = kp.c_re_r;
        pfx.kautz_c_im_r[k] = kp.c_im_r;
    }
    pfx
}

fn materialize_full_tier_view(model: &SonaModelF64, ti: usize) -> SonaModelF64 {
    let ti = ti.min(3);
    let q_count = TIER_QUADS[ti];
    let mut out = model.clone();
    out.active_fir_taps = model.active_fir_taps.min(TIER_FIR_TAPS[ti]);
    out.active_kautz_pairs = model.active_kautz_pairs.min(TIER_KAUTZ_PAIRS[ti]);
    if ti == 0 {
        out.phasor_stereo_phase = [0.0; 4];
    }
    if let Some(ovr) = model.tier_overrides[ti].as_deref() {
        out.pre_conv_u_gain = ovr.pre_conv_u_gain;
        out.pre_conv_hp_gain = ovr.pre_conv_hp_gain;
        out.direct_s2_u_gain = ovr.direct_s2_u_gain;
        out.direct_s2_hp_gain = ovr.direct_s2_hp_gain;
        for row in 0..(q_count * 4) {
            out.w_ro[row] = ovr.w_ro[row];
        }
        let f_cap = out.active_fir_taps.min(NUM_FIR_TAPS_ULTRA);
        out.fir_l[..f_cap].copy_from_slice(&ovr.fir_l[..f_cap]);
        out.fir_r[..f_cap].copy_from_slice(&ovr.fir_r[..f_cap]);
        let k_cap = out.active_kautz_pairs.min(out.kautz.len());
        for k in 0..k_cap {
            if out.kautz[k].r_low > 0.0 && ovr.kautz_b_gamma[k] > 0.0 {
                out.kautz[k].b_gamma = ovr.kautz_b_gamma[k];
                out.kautz[k].c_re_l = ovr.kautz_c_re_l[k];
                out.kautz[k].c_im_l = ovr.kautz_c_im_l[k];
                out.kautz[k].c_re_r = ovr.kautz_c_re_r[k];
                out.kautz[k].c_im_r = ovr.kautz_c_im_r[k];
            } else {
                out.kautz[k].b_gamma = 0.0;
                out.kautz[k].c_re_l = 0.0;
                out.kautz[k].c_im_l = 0.0;
                out.kautz[k].c_re_r = 0.0;
                out.kautz[k].c_im_r = 0.0;
            }
        }
    }
    out
}

fn zoh_kautz_pair_for_host_sr(pair: &KautzPairF64, sample_rate_hz: f64) -> KautzPairF64 {
    let sr = if sample_rate_hz.is_finite() && sample_rate_hz > 0.0 {
        sample_rate_hz
    } else {
        48_000.0
    };
    let rho = 48_000.0 / sr;
    if (rho - 1.0).abs() <= 1.0e-12 || pair.r_low <= 0.0 || pair.b_gamma <= 0.0 {
        return *pair;
    }
    let r_base = pair.r_low.clamp(KAUTZ_R_MIN, KAUTZ_R_MAX);
    let r_pre = pair.r_low.clamp(KAUTZ_R_MIN, KAUTZ_R_ZOH_PRE_MAX);
    let th_pre = pair.theta.clamp(0.0, KAUTZ_THETA_MAX);
    let r_host = r_pre.powf(rho).clamp(KAUTZ_R_MIN, KAUTZ_R_MAX);
    let th_host = (rho * th_pre).clamp(KAUTZ_THETA_ZOH_MIN, KAUTZ_THETA_MAX);
    let norm_base = (1.0 - r_base * r_base).max(KAUTZ_OMR2_MIN).sqrt();
    let norm_host = (1.0 - r_host * r_host).max(KAUTZ_OMR2_MIN).sqrt();
    let mut out = *pair;
    out.r_low = r_host;
    out.theta = th_host;
    out.b_gamma = pair.b_gamma * (norm_host / norm_base);
    out
}

fn host_onset_delay_samp(onset_48k: u16, sample_rate_hz: f64) -> usize {
    let clamped = f64::from(onset_48k.min(1_023));
    if (sample_rate_hz - 48_000.0).abs() <= 1.0e-6 {
        clamped as usize
    } else {
        ((clamped * (sample_rate_hz / 48_000.0))
            .round()
            .clamp(0.0, 1_023.0)) as usize
    }
}

fn eval_kautz_pair_re_im_basis(
    pair: &KautzPairF64,
    pre_l: &[f64],
    pre_r: &[f64],
    sample_rate_hz: f64,
) -> ([Vec<f64>; 2], [Vec<f64>; 2]) {
    let n = pre_l.len().min(pre_r.len());
    let d = host_onset_delay_samp(pair.onset_delay_samp, sample_rate_hz);
    let cc = if pair.c_cross.is_finite() {
        pair.c_cross.clamp(-2.0, 2.0)
    } else {
        0.0
    };
    let mut u_l = vec![0.0_f64; n];
    let mut u_r = vec![0.0_f64; n];
    for t in d..n {
        let xl = pre_l[t - d];
        let xr = pre_r[t - d];
        u_l[t] = xl + cc * xr;
        u_r[t] = xr + cc * xl;
    }
    let zoh = zoh_kautz_pair_for_host_sr(pair, sample_rate_hz);
    let mut unit_re = zoh;
    unit_re.c_re_l = 1.0;
    unit_re.c_im_l = 0.0;
    unit_re.c_re_r = 1.0;
    unit_re.c_im_r = 0.0;
    let mut unit_im = zoh;
    unit_im.c_re_l = 0.0;
    unit_im.c_im_l = 1.0;
    unit_im.c_re_r = 0.0;
    unit_im.c_im_r = 1.0;
    let (re_l, _) = eval_kautz_modal_and_adjoint(&u_l, &[unit_re], None, None);
    let (im_l, _) = eval_kautz_modal_and_adjoint(&u_l, &[unit_im], None, None);
    let (re_r, _) = eval_kautz_modal_and_adjoint(&u_r, &[unit_re], None, None);
    let (im_r, _) = eval_kautz_modal_and_adjoint(&u_r, &[unit_im], None, None);
    ([re_l, im_l], [re_r, im_r])
}

fn is_crossbar_coupled(model: &SonaModelF64, q_count: usize) -> bool {
    let lanes = (q_count * 4).min(model.opt_to_lr.len());
    model.opt_to_lr[..lanes]
        .iter()
        .any(|lr| lr[0].abs() > 1.0e-12 || lr[1].abs() > 1.0e-12)
}

fn extract_pre_conv_from_probe_diff(
    probe_pre: &[f64],
    zero_pre: &[f64],
    sr: f64,
    probe_kautz: Option<&KautzPairF64>,
) -> Vec<f64> {
    let n = probe_pre.len().min(zero_pre.len());
    let diff: Vec<f64> = (0..n).map(|t| probe_pre[t] - zero_pre[t]).collect();
    if let Some(pair) = probe_kautz {
        let zoh = zoh_kautz_pair_for_host_sr(pair, sr);
        let (st, ct) = zoh.theta.sin_cos();
        let ar = zoh.r_low * ct;
        let ai = zoh.r_low * st;
        let inv_bg = if zoh.bg_positive() {
            1.0 / zoh.b_gamma
        } else {
            1.0
        };
        let mut out = vec![0.0_f64; n];
        let (mut sr_s, mut si_s) = (0.0_f64, 0.0_f64);
        for t in 0..n {
            // diff[t] = 2 * c_re * (ar*sr_prev - ai*si_prev + bg*u[t]) - 2 * c_im * (ai*sr_prev + ar*si_prev)
            // With c_re = 0.5, c_im = 0.0: diff[t] = ar*sr_prev - ai*si_prev + bg*u[t]
            let nr = diff[t];
            let ni = ai * sr_s + ar * si_s;
            let u_t = (nr - (ar * sr_s - ai * si_s)) * inv_bg;
            out[t] = u_t;
            sr_s = nr;
            si_s = ni;
        }
        return out;
    }
    diff
}

trait BgPositive {
    fn bg_positive(&self) -> bool;
}
impl BgPositive for KautzPairF64 {
    fn bg_positive(&self) -> bool {
        self.b_gamma.is_finite() && self.b_gamma > 1.0e-12
    }
}

struct ChannelFirKautzSol {
    fir: Vec<f64>,
    kautz_re_im: Vec<(f64, f64)>,
}

pub(super) fn is_dry_identity_tank(model: &SonaModelF64) -> bool {
    let dry_one = (model.tank_dry_mix - 1.0).abs() <= 1.0e-6;
    let no_wet = model.op_t_wet_scale.abs() <= 1.0e-9
        || model.transport_quads.iter().all(|tq| {
            tq.wet_tap_l
                .iter()
                .chain(tq.wet_tap_r.iter())
                .all(|&w| w.abs() <= 1.0e-9)
        });
    dry_one && no_wet
}

#[allow(clippy::too_many_arguments)]
fn solve_channel_fir_kautz(
    runner: &TrainRunner,
    pre_ch: &[f64],
    tgt_ch: &[f64],
    kautz_basis: &[[Vec<f64>; 2]],
    fir_basis: &HostFirLinearBasis,
    fir_cap: usize,
    w_start: usize,
) -> Result<ChannelFirKautzSol, DnamError> {
    let n = pre_ch.len();
    let m = n - w_start;
    let k_len = kautz_basis.len();
    let dim = fir_cap + 2 * k_len;
    let mut feats = Vec::with_capacity(dim * m);
    for tap in 0..fir_cap {
        let col_full = fir_basis.convolve_column(tap, pre_ch);
        feats.extend(col_full[w_start..n].iter().map(|&v| v as f32));
    }
    for pair_col in kautz_basis {
        for ch_basis in pair_col {
            feats.extend(ch_basis[w_start..n].iter().map(|&v| v as f32));
        }
    }
    let tgt_f32: Vec<f32> = tgt_ch[w_start..n].iter().map(|&v| v as f32).collect();
    let (gram, rhs) = assemble_ozaki_normal_equations(runner, &feats, &tgt_f32, m, dim, 1, false)
        .map_err(map_err)?;
    let rhs_col: Vec<f64> = rhs.iter().map(|r| r[0]).collect();
    let max_diag = (0..dim)
        .filter_map(|i| gram.get(uplo_u_index(i, i)).copied())
        .fold(0.0_f64, f64::max);
    let ridge = if fir_basis.is_native_48k() {
        PRESERVED_HYBRID_RIDGE
    } else {
        (1.0e-5 * max_diag).max(PRESERVED_HYBRID_RIDGE)
    };
    let (mut sol, _) =
        solve_uplo_adaptive_ridge(dim, &gram, &rhs_col, &[], None, ridge).map_err(map_err)?;
    if !fir_basis.is_native_48k() && fir_cap > 0 {
        let mut fir_comp = sol[..fir_cap].to_vec();
        if fir_basis.compensate_fir_for_vm_dc_norm(&mut fir_comp, fir_cap) {
            sol[..fir_cap].copy_from_slice(&fir_comp);
        } else {
            let tap_cols: Vec<(usize, usize)> = (0..fir_cap).map(|tap| (tap, tap)).collect();
            let _ = fir_basis.dc_constraint_vector_and_enforce_with_gram(
                &mut sol[..dim],
                &gram,
                dim,
                &tap_cols,
            );
        }
    }
    let fir: Vec<f64> = sol[..fir_cap]
        .iter()
        .map(|&v| v.clamp(-FIR_TAP_MAX_ABS, FIR_TAP_MAX_ABS))
        .collect();
    let kautz = (0..k_len)
        .map(|idx| {
            let re = sol[fir_cap + 2 * idx].clamp(-KAUTZ_RESIDUE_MAX_ABS, KAUTZ_RESIDUE_MAX_ABS);
            let im =
                sol[fir_cap + 2 * idx + 1].clamp(-KAUTZ_RESIDUE_MAX_ABS, KAUTZ_RESIDUE_MAX_ABS);
            (re, im)
        })
        .collect();
    Ok(ChannelFirKautzSol {
        fir,
        kautz_re_im: kautz,
    })
}

/// Builds a readout-preserving spectral bus hybrid model from `base` without overwriting non-bus
/// `core_quads`, non-bus `w_ro`, or `tier_overrides` via MSE-only `Pass 3`.
///
/// Installs the 4 `pre_conv` spectral bus lanes (`+48, +48, +48, -24`, `adaa_drive = 1/32`) on
/// quiet unanchored `Arena 0` lanes, zeroes `pre_conv_*` and `direct_s2_u_gain` (and optionally
/// `direct_s2_hp_gain`), and solves per-tier regularized `FIR + Kautz` compensation across all
/// four tiers (`Lite..Ultra`).
pub(super) fn solve_preserved_spectral_bus_hybrid(
    runner: &TrainRunner,
    base: &SonaModelF64,
    pairs: &StereoTrainingPairs<'_>,
    warmup: usize,
    pivot_hz: f64,
    excluded_mask: Option<&[bool; 16]>,
    zero_direct_s2_hp: bool,
) -> Result<Option<SonaModelF64>, DnamError> {
    let n = pairs.aligned_len();
    if n <= MIN_SOLVE_FRAMES || !is_dry_identity_tank(base) {
        return Ok(None);
    }

    let mut cand = base.clone();
    cand.active_fir_taps = cand.active_fir_taps.max(Tier::Ultra.early_fir_taps());
    cand.pre_conv_u_gain = [0.0, 0.0];
    cand.pre_conv_hp_gain = [0.0, 0.0];
    cand.direct_s2_u_gain = [0.0, 0.0];
    if zero_direct_s2_hp {
        cand.direct_s2_hp_gain = [0.0, 0.0];
    }

    let svf_g = compute_bus_svf_g(cand.sample_rate_hz, pivot_hz);
    let mut bus_lanes = [0_usize; 4];
    for q in 0..4 {
        let l_q = select_quietest_lane_across_tiers(&cand, q, excluded_mask);
        bus_lanes[q] = q * 4 + l_q;
        clear_lane_interblock_and_mod_links(&mut cand, q, l_q);
        configure_single_bus_lane(&mut cand.core_quads[q], q, l_q, svf_g);
        let w_pre = if q == 3 {
            super::DEDICATED_PRE_DIR_WEIGHT
        } else {
            super::DEDICATED_PRE_BAND_WEIGHT
        };
        cand.w_ro[bus_lanes[q]] = [0.0; 12];
        cand.w_ro[bus_lanes[q]][0] = w_pre;
        cand.w_ro[bus_lanes[q]][1] = w_pre;
    }

    let mut cand_zero_proto = cand.clone();
    cand_zero_proto.fir_l.fill(0.0);
    cand_zero_proto.fir_r.fill(0.0);
    for kp in &mut cand_zero_proto.kautz {
        kp.c_re_l = 0.0;
        kp.c_im_l = 0.0;
        kp.c_re_r = 0.0;
        kp.c_im_r = 0.0;
    }
    for (ti, ov_slot) in cand_zero_proto.tier_overrides.iter_mut().enumerate() {
        let mut ov = ov_slot
            .as_deref()
            .cloned()
            .unwrap_or_else(|| snapshot_prefix_from_model(base));
        ov.pre_conv_u_gain = [0.0, 0.0];
        ov.pre_conv_hp_gain = [0.0, 0.0];
        ov.direct_s2_u_gain = [0.0, 0.0];
        if zero_direct_s2_hp {
            ov.direct_s2_hp_gain = [0.0, 0.0];
        }
        for q in 0..4 {
            let w_pre = if q == 3 {
                super::DEDICATED_PRE_DIR_WEIGHT
            } else {
                super::DEDICATED_PRE_BAND_WEIGHT
            };
            ov.w_ro[bus_lanes[q]] = [0.0; 12];
            ov.w_ro[bus_lanes[q]][0] = w_pre;
            ov.w_ro[bus_lanes[q]][1] = w_pre;
        }
        ov.fir_l.fill(0.0);
        ov.fir_r.fill(0.0);
        ov.kautz_c_re_l.fill(0.0);
        ov.kautz_c_im_l.fill(0.0);
        ov.kautz_c_re_r.fill(0.0);
        ov.kautz_c_im_r.fill(0.0);
        *ov_slot = Some(Box::new(ov));
        let _ = ti;
    }

    let in_l = &pairs.in_l[..n];
    let in_r = &pairs.in_r[..n];
    let is_48k = (cand.sample_rate_hz - 48_000.0).abs() <= 1.0;
    let probe_kautz_pair = KautzPairF64 {
        r_low: KAUTZ_R_MIN,
        theta: 0.0,
        b_gamma: 1.0,
        c_re_l: 0.5,
        c_im_l: 0.0,
        c_re_r: 0.5,
        c_im_r: 0.0,
        onset_delay_samp: 0,
        c_cross: 0.0,
    };
    let w_start = warmup.min(n.saturating_sub(MIN_SOLVE_FRAMES));
    if n <= w_start + MIN_SOLVE_FRAMES {
        return Ok(None);
    }

    for ti in 0..4 {
        let q_count = TIER_QUADS[ti];
        if is_crossbar_coupled(base, q_count) {
            return Ok(None);
        }
        let mut base_view = materialize_full_tier_view(base, ti);
        base_view.tank_dry_mix = 1.0;
        base_view.op_t_wet_scale = 0.0;

        let mut cand_zero_view = materialize_full_tier_view(&cand_zero_proto, ti);
        cand_zero_view.tank_dry_mix = 1.0;
        cand_zero_view.op_t_wet_scale = 0.0;

        let mut cand_probe_view = cand_zero_view.clone();
        if is_48k {
            cand_probe_view.active_fir_taps = cand_probe_view.active_fir_taps.max(1);
            cand_probe_view.fir_l[0] = 1.0;
            cand_probe_view.fir_r[0] = 1.0;
        } else {
            cand_probe_view.active_kautz_pairs = cand_probe_view.active_kautz_pairs.max(1);
            cand_probe_view.kautz[0] = probe_kautz_pair;
        }

        let buf_base =
            eval_model_pass2_audio_with_checkpoints(runner, &base_view, in_l, in_r, q_count, false)
                .map_err(map_err)?;
        let buf_cand = eval_model_pass2_audio_with_checkpoints(
            runner,
            &cand_zero_view,
            in_l,
            in_r,
            q_count,
            false,
        )
        .map_err(map_err)?;
        let buf_probe = eval_model_pass2_audio_with_checkpoints(
            runner,
            &cand_probe_view,
            in_l,
            in_r,
            q_count,
            false,
        )
        .map_err(map_err)?;

        let base_l = buf_base.pred_l();
        let base_r = buf_base.pred_r();
        let cand_l = buf_cand.pred_l();
        let cand_r = buf_cand.pred_r();
        let probe_l = buf_probe.pred_l();
        let probe_r = buf_probe.pred_r();
        if base_l.len() < n || cand_l.len() < n || probe_l.len() < n {
            return Ok(None);
        }

        let pre_l = extract_pre_conv_from_probe_diff(
            probe_l,
            cand_l,
            cand.sample_rate_hz,
            (!is_48k).then_some(&probe_kautz_pair),
        );
        let pre_r = extract_pre_conv_from_probe_diff(
            probe_r,
            cand_r,
            cand.sample_rate_hz,
            (!is_48k).then_some(&probe_kautz_pair),
        );

        let fir_cap = TIER_FIR_TAPS[ti].min(cand.active_fir_taps);
        let k_cap = TIER_KAUTZ_PAIRS[ti]
            .min(cand.active_kautz_pairs)
            .min(cand.kautz.len());
        let ovr_opt = cand_zero_proto.tier_overrides[ti].as_deref();
        let tier_kautz: Vec<KautzPairF64> = (0..k_cap)
            .map(|k| {
                let mut kp = cand.kautz[k];
                if let Some(ovr) = ovr_opt {
                    kp.b_gamma = ovr.kautz_b_gamma[k];
                }
                kp
            })
            .collect();
        let active_k: Vec<usize> = (0..k_cap)
            .filter(|&k| tier_kautz[k].r_low > 0.0 && tier_kautz[k].b_gamma > 0.0)
            .collect();

        let mut k_basis_l = Vec::with_capacity(active_k.len());
        let mut k_basis_r = Vec::with_capacity(active_k.len());
        for &k in &active_k {
            let (bl, br) =
                eval_kautz_pair_re_im_basis(&tier_kautz[k], &pre_l, &pre_r, cand.sample_rate_hz);
            k_basis_l.push(bl);
            k_basis_r.push(br);
        }

        let tgt_l: Vec<f64> = (0..n).map(|t| base_l[t] - cand_l[t]).collect();
        let tgt_r: Vec<f64> = (0..n).map(|t| base_r[t] - cand_r[t]).collect();
        let fir_basis = HostFirLinearBasis::new(cand.sample_rate_hz, fir_cap);
        let sol_l = solve_channel_fir_kautz(
            runner, &pre_l, &tgt_l, &k_basis_l, &fir_basis, fir_cap, w_start,
        )?;
        let sol_r = solve_channel_fir_kautz(
            runner, &pre_r, &tgt_r, &k_basis_r, &fir_basis, fir_cap, w_start,
        )?;

        let mut ov = cand_zero_proto.tier_overrides[ti]
            .as_deref()
            .cloned()
            .unwrap_or_else(|| snapshot_prefix_from_model(&cand_zero_proto));
        ov.fir_l[..fir_cap].copy_from_slice(&sol_l.fir);
        ov.fir_r[..fir_cap].copy_from_slice(&sol_r.fir);
        for (idx, &k) in active_k.iter().enumerate() {
            ov.kautz_c_re_l[k] = sol_l.kautz_re_im[idx].0;
            ov.kautz_c_im_l[k] = sol_l.kautz_re_im[idx].1;
            ov.kautz_c_re_r[k] = sol_r.kautz_re_im[idx].0;
            ov.kautz_c_im_r[k] = sol_r.kautz_re_im[idx].1;
        }
        if ti == 3 {
            cand.fir_l = ov.fir_l;
            cand.fir_r = ov.fir_r;
            for (k, kp) in cand.kautz.iter_mut().enumerate() {
                kp.c_re_l = ov.kautz_c_re_l[k];
                kp.c_im_l = ov.kautz_c_im_l[k];
                kp.c_re_r = ov.kautz_c_re_r[k];
                kp.c_im_r = ov.kautz_c_im_r[k];
            }
        }
        cand.tier_overrides[ti] = Some(Box::new(ov));
    }
    cand.prefix_override_needed = [false, true, true, true];
    Ok(Some(cand))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dnam_vm::SonaVm;
    use dnam_vm::math::DefaultMathBackend;
    use std::f64::consts::TAU;

    #[test]
    fn test_preserved_hybrid_matches_base_across_lite_and_ultra_with_active_bus() {
        let n = 4_096_usize;
        let sr = 48_000.0_f64;
        let mut in_l = vec![0.0_f64; n];
        let mut in_r = vec![0.0_f64; n];
        for i in 0..n {
            let t = (i as f64) / sr;
            let s = 0.25 * (TAU * 180.0 * t).sin()
                + 0.20 * (TAU * 1_100.0 * t).sin()
                + 0.15 * (TAU * 5_600.0 * t).sin();
            in_l[i] = s;
            in_r[i] = 0.85 * s;
        }
        let mut base = SonaModelF64::new(sr);
        base.active_fir_taps = 64;
        base.active_kautz_pairs = 4;
        base.ro_pole_48k = 0.92;
        base.direct_s2_u_gain = [0.35, 0.35];
        base.direct_s2_hp_gain = [0.40, 0.40];
        base.pre_conv_u_gain = [0.5, 0.5];
        base.fir_l[0] = 0.6;
        base.fir_l[1] = -0.2;
        base.fir_r[0] = 0.6;
        base.fir_r[1] = -0.2;
        base.core_quads[4].adaa_drive[0] = 1.5;
        base.core_quads[4].out_gain[0] = 0.3;
        base.w_ro[16][6] = 0.15;
        base.w_ro[16][7] = 0.15;
        base.kautz[0] = KautzPairF64 {
            r_low: 0.96,
            theta: 0.08,
            b_gamma: 0.35,
            c_re_l: 0.12,
            c_im_l: -0.05,
            c_re_r: 0.12,
            c_im_r: -0.05,
            onset_delay_samp: 16,
            c_cross: 0.0,
        };

        let render_tier = |m: &SonaModelF64, tier: Tier| -> (Vec<f64>, Vec<f64>) {
            let bin = dnam_train::encode_model_to_dnam_bin(
                m,
                dnam_train::Pass5EmitConfig {
                    calibrate_lufs_trims: false,
                    ..dnam_train::Pass5EmitConfig::default()
                },
            )
            .unwrap();
            let mut vm =
                SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, tier, sr as f32).unwrap();
            let lat = vm.get_latency_samples();
            let mut pl: Vec<f32> = in_l.iter().map(|&v| v as f32).collect();
            let mut pr: Vec<f32> = in_r.iter().map(|&v| v as f32).collect();
            pl.resize(n + lat, 0.0);
            pr.resize(n + lat, 0.0);
            let (mut ol, mut or) = (vec![0.0_f32; n + lat], vec![0.0_f32; n + lat]);
            vm.process_block(&pl, &pr, &mut ol, &mut or).unwrap();
            (
                ol[lat..lat + n].iter().copied().map(f64::from).collect(),
                or[lat..lat + n].iter().copied().map(f64::from).collect(),
            )
        };
        let (tgt_l, tgt_r) = render_tier(&base, Tier::Ultra);
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };
        let runner = TrainRunner::cpu();
        let hybrid =
            solve_preserved_spectral_bus_hybrid(&runner, &base, &pairs, 256, 2_000.0, None, true)
                .unwrap()
                .expect("preserved hybrid built");
        assert_eq!(hybrid.pre_conv_u_gain, [0.0, 0.0]);
        assert_eq!(hybrid.direct_s2_u_gain, [0.0, 0.0]);
        assert_eq!(hybrid.direct_s2_hp_gain, [0.0, 0.0]);
        assert_eq!(hybrid.w_ro[16][6], 0.15);

        for tier in [Tier::Lite, Tier::Ultra] {
            let (bl, br) = render_tier(&base, tier);
            let (hl, hr) = render_tier(&hybrid, tier);
            let mut err_sq = 0.0_f64;
            let mut sig_sq = 0.0_f64;
            for i in 512..n {
                err_sq += (hl[i] - bl[i]).powi(2) + (hr[i] - br[i]).powi(2);
                sig_sq += bl[i].powi(2) + br[i].powi(2);
            }
            let nmse_db = 10.0 * (err_sq / sig_sq.max(1e-18)).log10();
            assert!(
                nmse_db < -50.0,
                "{tier:?} preserved_hybrid mismatch too high: {nmse_db:.2} dB"
            );
        }
    }

    #[test]
    fn test_preserved_hybrid_broadband_noise_matches_base() {
        let n = 8_192_usize;
        let sr = 48_000.0_f64;
        let mut in_l = vec![0.0_f64; n];
        let mut rng = 0x1234_5678_9ABC_DEF0_u64;
        for (i, dst) in in_l.iter_mut().enumerate() {
            let t = (i as f64) / sr;
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let white = ((rng >> 11) as f64 / ((1_u64 << 53) as f64)) * 2.0 - 1.0;
            *dst = 0.25 * white
                + 0.18 * (TAU * 110.0 * t).sin()
                + 0.12 * (TAU * 440.0 * t).sin()
                + 0.10 * (TAU * 2_200.0 * t).sin()
                + 0.08 * (TAU * 7_500.0 * t).sin();
        }
        let mut base = SonaModelF64::new(sr);
        base.active_fir_taps = 48;
        base.ro_pole_48k = 0.5;
        base.pre_conv_u_gain = [1.0, 1.0];
        base.direct_s2_u_gain = [-0.1476, -0.1476];
        base.direct_s2_hp_gain = [0.4521, 0.4521];
        base.fir_l[..6].copy_from_slice(&[-0.1591, 0.2678, 0.4603, 0.4261, -0.3509, 0.2334]);
        base.fir_r[..6].copy_from_slice(&[-0.1591, 0.2678, 0.4603, 0.4261, -0.3509, 0.2334]);
        let render_tier = |m: &SonaModelF64, tier: Tier| -> Vec<f64> {
            let bin = dnam_train::encode_model_to_dnam_bin(
                m,
                dnam_train::Pass5EmitConfig {
                    calibrate_lufs_trims: false,
                    ..dnam_train::Pass5EmitConfig::default()
                },
            )
            .unwrap();
            let mut vm =
                SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, tier, sr as f32).unwrap();
            let lat = vm.get_latency_samples();
            let mut pl: Vec<f32> = in_l.iter().map(|&v| v as f32).collect();
            pl.resize(n + lat, 0.0);
            let (mut ol, mut or) = (vec![0.0_f32; n + lat], vec![0.0_f32; n + lat]);
            vm.process_block(&pl, &pl, &mut ol, &mut or).unwrap();
            ol[lat..lat + n].iter().copied().map(f64::from).collect()
        };
        let tgt_l = render_tier(&base, Tier::Ultra);
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_l,
            target_l: &tgt_l,
            target_r: &tgt_l,
        };
        let runner = TrainRunner::cpu();
        let hybrid =
            solve_preserved_spectral_bus_hybrid(&runner, &base, &pairs, 256, 3_904.0, None, true)
                .unwrap()
                .expect("preserved hybrid built");
        let mut errs = Vec::new();
        for tier in [Tier::Lite, Tier::Ultra] {
            let bl = render_tier(&base, tier);
            let hl = render_tier(&hybrid, tier);
            let mut err_sq = 0.0_f64;
            let mut sig_sq = 0.0_f64;
            for i in 512..n {
                err_sq += (hl[i] - bl[i]).powi(2);
                sig_sq += bl[i].powi(2);
            }
            let nmse_db = 10.0 * (err_sq / sig_sq.max(1e-18)).log10();
            errs.push(format!("{tier:?}={nmse_db:.2}dB"));
        }
        // Also test pure 2-sample causal delay without lag-0 direct_s2!
        let mut base_d2 = SonaModelF64::new(sr);
        base_d2.active_fir_taps = 48;
        base_d2.pre_conv_u_gain = [1.0, 1.0];
        base_d2.direct_s2_u_gain = [0.0, 0.0];
        base_d2.direct_s2_hp_gain = [0.0, 0.0];
        base_d2.fir_l[2] = 1.0;
        base_d2.fir_r[2] = 1.0;
        let tgt_d2 = render_tier(&base_d2, Tier::Ultra);
        let pairs_d2 = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_l,
            target_l: &tgt_d2,
            target_r: &tgt_d2,
        };
        let hyd_d2 = solve_preserved_spectral_bus_hybrid(
            &runner, &base_d2, &pairs_d2, 256, 3_904.0, None, true,
        )
        .unwrap()
        .unwrap();
        let bl2 = render_tier(&base_d2, Tier::Lite);
        let hl2 = render_tier(&hyd_d2, Tier::Lite);
        let eb2 =
            eval_model_pass2_audio_with_checkpoints(&runner, &base_d2, &in_l, &in_l, 4, false)
                .unwrap();
        let eh2 = eval_model_pass2_audio_with_checkpoints(&runner, &hyd_d2, &in_l, &in_l, 4, false)
            .unwrap();
        let nmse = |a: &[f64], b: &[f64]| -> f64 {
            let mut e = 0.0_f64;
            let mut s = 0.0_f64;
            for i in 512..n {
                e += (a[i] - b[i]).powi(2);
                s += b[i].powi(2);
            }
            10.0 * (e / s.max(1e-18)).log10()
        };
        let d2_db = nmse(&hl2, &bl2);
        let d2_eval_db = nmse(eh2.pred_l(), eb2.pred_l());
        let d2_vm_vs_eval_base = nmse(&bl2, eb2.pred_l());
        let d2_vm_vs_eval_hyd = nmse(&hl2, eh2.pred_l());
        let bl2_u = render_tier(&base_d2, Tier::Ultra);
        let hl2_u = render_tier(&hyd_d2, Tier::Ultra);
        let d2_ultra_db = nmse(&hl2_u, &bl2_u);
        assert!(
            d2_db < -34.0 && errs.len() == 2,
            "broadband mismatches: {:?}, d2_lite={d2_db:.2}dB, d2_ultra={d2_ultra_db:.2}dB, eval={d2_eval_db:.2}dB, vm_eval_base={d2_vm_vs_eval_base:.2}dB, vm_eval_hyd={d2_vm_vs_eval_hyd:.2}dB, fir={:?}",
            errs,
            &hyd_d2.fir_l[..8]
        );
    }
}
