//! Incremental ERB frequency-domain `[16, 32, 48, 64]` `1x` `T` reflection + additive coupled
//! `[L_4 -> M_4 -> L_5]` modal strip refinement for `Full`, `Pro`, and `Ultra` acoustic tiers
//! (`ADR-0030`, `REQ-5.5`, `REQ-5.6`).

use core::f64::consts::{PI, TAU};

mod td_modal_varpro;
pub(super) mod td_refl_polish;

use dnam_kernels::OS_RATE_THRESH_192K_352K8_HZ;
use dnam_vm::bin::{
    DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT, DnamBinView, STRIP_POST_S3_MODAL_BIQUADS,
};
use dnam_vm::{SonaVm, Tier};

use crate::error::TrainError;
use crate::math::DefaultMathBackend;
use crate::solver::eval::{
    CORE_PDC_BYPASS_1X, CORE_PDC_LIVE_2X, SonaV5EvalConfig, eval_v5_model_forward,
};
use crate::solver::model::{SonaV5ModelF64, SparseErTapF64, encode_v5_model_to_dnam_bin};
use crate::solver::vector_fit::{
    DualModeMasterTarget, SparseErErbCtx, eval_sparse_er_at_freqs,
    project_coupled_modal_into_strip_l45, relocate_poles_vector_fitting,
    solve_coupled_modal_and_g0_dual_erb, solve_sparse_er_gains_erb,
};

use td_modal_varpro::{
    build_broadband_erb_kautz_poles, init_strip_l45_poles_zero_readout,
    solve_tier_l45_modal_readouts_time_domain,
};
use td_refl_polish::{eval_wire_snapped_l45_strip_at_freqs, tier_acoustic_master_weight};

use super::super::wire_snap::{
    set_strip_unity_passthrough, snap_tier_to_exact_wire, tier_new_strip_range,
};
use super::AcousticTierSelectionCtx;

/// Optional `Master 4x` (`offline_bounce = true`, `192 kHz` core) ERB transfer measurement.
pub(super) struct Master4xStripsErbMeasurement {
    pub prev_l: Vec<[f64; 2]>,
    pub prev_r: Vec<[f64; 2]>,
    pub target_h_l: Vec<[f64; 2]>,
    pub target_h_r: Vec<[f64; 2]>,
    pub master_sr: f64,
}

/// Mode-matched ERB transfer measurement of the locked lower-tier strips and target spectrum.
pub(super) struct LockedStripsErbMeasurement {
    pub prev_l: Vec<[f64; 2]>,
    pub prev_r: Vec<[f64; 2]>,
    pub target_h_l: Vec<[f64; 2]>,
    pub target_h_r: Vec<[f64; 2]>,
    pub core_sr: f64,
    pub master: Option<Master4xStripsErbMeasurement>,
}

/// Populated new-tier reflection summary: `wls_range` marks `[refl_range.start..wls_end]` of newly
/// unlocked unestimated cepstral reflections (`gain_l == 0 && gain_r == 0`) whose stereo gains are
/// solved by WLS, while pre-solved/cross-term taps keep their exact gains from `er_pool`.
pub(super) struct PopulatedReflSlice {
    pub any_added: bool,
    pub wls_range: core::ops::Range<usize>,
    pub used_end: usize,
}

/// Populates `cand.t_reflections[refl_range]` from `er_pool[refl_range]`, placing any unestimated
/// zero-gain cepstral taps first (inside `wls_range`) followed by closed-form pre-solved taps
/// (`REQ-5.6`).
pub(super) fn populate_new_tier_reflections(
    cand: &mut SonaV5ModelF64,
    er_pool: &[SparseErTapF64],
    refl_range: &core::ops::Range<usize>,
    sr: f64,
) -> PopulatedReflSlice {
    let scale_to_48k = 48_000.0 / sr.max(8_000.0);
    let mut unestimated = Vec::new();
    let mut presolved = Vec::new();
    for r in refl_range.clone() {
        if let Some(&tap) = er_pool.get(r)
            && tap.delay_samples_48k > 0.0
        {
            if tap.gain_l == 0.0 && tap.gain_r == 0.0 {
                unestimated.push(tap);
            } else {
                presolved.push(tap);
            }
        }
    }

    let mut cursor = refl_range.start;
    for tap in unestimated {
        if cursor >= refl_range.end {
            break;
        }
        let lag_host = tap.delay_samples_48k / scale_to_48k;
        let collides = cand.t_reflections[..cursor].iter().any(|t| {
            t.delay_samples_48k > 0.0
                && ((t.delay_samples_48k / scale_to_48k) - lag_host).abs() < 0.5
        });
        if !collides {
            cand.t_reflections[cursor] = tap;
            cursor += 1;
        }
    }
    let wls_end = cursor;
    for tap in presolved {
        if cursor >= refl_range.end {
            break;
        }
        let lag_host = tap.delay_samples_48k / scale_to_48k;
        let collides = cand.t_reflections[..cursor].iter().any(|t| {
            t.delay_samples_48k > 0.0
                && ((t.delay_samples_48k / scale_to_48k) - lag_host).abs() < 0.25
                && (t.damp_log2_fc_hz - tap.damp_log2_fc_hz).abs() < 0.1
        });
        if !collides {
            cand.t_reflections[cursor] = tap;
            cursor += 1;
        }
    }

    PopulatedReflSlice {
        any_added: cursor > refl_range.start,
        wls_range: refl_range.start..wls_end,
        used_end: cursor,
    }
}

pub(super) fn eval_vm_master4x_ir(
    model: &SonaV5ModelF64,
    tier: Tier,
    sr: f64,
    in_l: &[f64],
    in_r: &[f64],
) -> Option<(Vec<f64>, Vec<f64>, usize)> {
    let bin = encode_v5_model_to_dnam_bin(model, tier).ok()?;
    let view = DnamBinView::parse(&bin).ok()?;
    let mut vm =
        SonaVm::<DefaultMathBackend>::from_view_owned(&view, tier, sr as f32, true).ok()?;
    let pdc = vm.get_latency_samples();
    let n = in_l.len().min(in_r.len());
    let il: Vec<f32> = in_l[..n].iter().map(|&v| v as f32).collect();
    let ir: Vec<f32> = in_r[..n].iter().map(|&v| v as f32).collect();
    let mut ol = vec![0.0_f32; n];
    let mut or_v = vec![0.0_f32; n];
    vm.process_block(&il, &ir, &mut ol, &mut or_v).ok()?;
    Some((
        ol.into_iter().map(f64::from).collect(),
        or_v.into_iter().map(f64::from).collect(),
        pdc,
    ))
}

fn eval_dft_bin_at_center(sig: &[f64], w: f64, center: f64, dc: f64, ds: f64) -> [f64; 2] {
    let phi0 = w * center;
    let (mut c, mut s) = (phi0.cos(), phi0.sin());
    let (mut re, mut im) = (0.0_f64, 0.0_f64);
    for &y in sig {
        re += y * c;
        im += y * s;
        let nc = c * dc - s * ds;
        let ns = c * ds + s * dc;
        c = nc;
        s = ns;
    }
    [re, im]
}

/// Solves `cand.t_reflections[wls_range]` stereo gains on the `2,048`-bin ERB target spectrum
/// `(target_h_l, target_h_r)` while holding all other taps (`..wls_range.start` and closed-form
/// cross-product taps `wls_range.end..tier_end`) fixed.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_new_refl_gains_erb(
    cand: &mut SonaV5ModelF64,
    wls_range: &core::ops::Range<usize>,
    tier_refl_end: usize,
    h_strips_l: &[[f64; 2]],
    h_strips_r: &[[f64; 2]],
    target_h_l: &[[f64; 2]],
    target_h_r: &[[f64; 2]],
    ctx: &AcousticTierSelectionCtx<'_>,
) -> Result<(), TrainError> {
    if wls_range.is_empty() {
        return Ok(());
    }
    let sr = ctx.cfg.sample_rate_hz.max(44_100.0);
    let freqs = &ctx.spec.freqs_hz;
    let n = freqs
        .len()
        .min(h_strips_l.len())
        .min(h_strips_r.len())
        .min(target_h_l.len())
        .min(target_h_r.len());
    let (er_prev_l, er_prev_r) =
        eval_sparse_er_at_freqs(&cand.t_reflections[..wls_range.start], &freqs[..n], sr);
    let (er_tail_l, er_tail_r) = if wls_range.end < tier_refl_end {
        eval_sparse_er_at_freqs(
            &cand.t_reflections[wls_range.end..tier_refl_end],
            &freqs[..n],
            sr,
        )
    } else {
        (vec![[0.0_f64; 2]; n], vec![[0.0_f64; 2]; n])
    };
    let g_di = cand.g_di_lr;
    let mut h_bla_eff_l = vec![[0.0_f64; 2]; n];
    let mut h_bla_eff_r = vec![[0.0_f64; 2]; n];
    let mut weights_act = vec![0.0_f64; n];
    for i in 0..n {
        let w_raw = ctx.spec.weights[i];
        weights_act[i] = if w_raw > 0.05 { w_raw } else { 0.0 };
        let [cl_r, cl_i] = h_strips_l[i];
        let el_r = er_prev_l[i][0] + er_tail_l[i][0];
        let el_i = er_prev_l[i][1] + er_tail_l[i][1];
        let locked_er_l = [cl_r * el_r - cl_i * el_i, cl_r * el_i + cl_i * el_r];
        h_bla_eff_l[i] = [
            target_h_l[i][0] - g_di[0] - locked_er_l[0],
            target_h_l[i][1] - locked_er_l[1],
        ];

        let [cr_r, cr_i] = h_strips_r[i];
        let er_r = er_prev_r[i][0] + er_tail_r[i][0];
        let er_i = er_prev_r[i][1] + er_tail_r[i][1];
        let locked_er_r = [cr_r * er_r - cr_i * er_i, cr_r * er_i + cr_i * er_r];
        h_bla_eff_r[i] = [
            target_h_r[i][0] - g_di[1] - locked_er_r[0],
            target_h_r[i][1] - locked_er_r[1],
        ];
    }
    let scale_48k = 48_000.0 / sr;
    let has_close_cluster = cand.t_reflections[wls_range.clone()]
        .iter()
        .enumerate()
        .any(|(a_idx, ta)| {
            cand.t_reflections[wls_range.clone()]
                .iter()
                .skip(a_idx + 1)
                .any(|tb| ((ta.delay_samples_48k - tb.delay_samples_48k) / scale_48k).abs() < 4.0)
        });
    let eff_ridge = if has_close_cluster {
        ctx.cfg.ridge_rel.max(1.0e-2)
    } else {
        ctx.cfg.ridge_rel.max(1.0e-5)
    };
    solve_sparse_er_gains_erb(
        &mut cand.t_reflections[wls_range.clone()],
        &SparseErErbCtx {
            freqs_hz: &freqs[..n],
            h_cab_l: &h_strips_l[..n],
            h_cab_r: &h_strips_r[..n],
            h_bla_l: &h_bla_eff_l,
            h_bla_r: &h_bla_eff_r,
            weights: &weights_act,
            sample_rate_hz: sr,
            ridge_rel: eff_ridge,
        },
    )
}

/// Measures the exact wire-quantized locked lower-tier strip transfer
/// $H_{\text{strips},<t}(\omega) / H_{\text{core}}(\omega)$ across `ctx.spec.freqs_hz` in `Live 2x`
/// (and `Master 4x` via `SonaVm` `offline_bounce = true` when `oversample_factor >= 2`).
pub(super) fn measure_locked_strips_erb_response(
    ctx: &AcousticTierSelectionCtx<'_>,
) -> Result<LockedStripsErbMeasurement, TrainError> {
    const IMP_LEN: usize = 8_192;
    const CORE_FIR_LEN: usize = 512;
    const IMP_OFFSET: usize = 64;

    let sr = ctx.cfg.sample_rate_hz.max(44_100.0);
    let m_live = if ctx.cfg.oversample_factor >= 2 && (sr as f32) <= OS_RATE_THRESH_192K_352K8_HZ {
        2_usize
    } else {
        1_usize
    };
    let pdc_live = if m_live == 2 {
        CORE_PDC_LIVE_2X
    } else {
        CORE_PDC_BYPASS_1X
    };
    let core_sr = sr * (m_live as f64);
    let mut imp = [0.0_f64; IMP_LEN];
    let zero = [0.0_f64; IMP_LEN];
    imp[IMP_OFFSET] = 1.0;

    let mut unity_probe = SonaV5ModelF64::new(sr);
    unity_probe.oversample_factor = ctx.cfg.oversample_factor;
    unity_probe.header_flags =
        ctx.cur_model.header_flags & (DNBN_FLAG_STEREO_OUT | DNBN_FLAG_SINGLE_INPUT);
    set_strip_unity_passthrough(&mut unity_probe.strips[0]);
    unity_probe.g_di_lr = [0.0, 0.0];
    snap_tier_to_exact_wire(&mut unity_probe, Tier::Lite)?;
    let fwd_core_live = eval_v5_model_forward(
        &unity_probe,
        &imp[..CORE_FIR_LEN],
        &imp[..CORE_FIR_LEN],
        &SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: ctx.cfg.oversample_factor,
            ..SonaV5EvalConfig::default()
        },
    )?;

    let mut cur_no_refl = ctx.cur_model.clone();
    cur_no_refl.t_reflections.fill(SparseErTapF64::default());
    cur_no_refl.g_di_lr = [0.0, 0.0];
    let single_in = (cur_no_refl.header_flags & DNBN_FLAG_SINGLE_INPUT) != 0;
    let prev_eval = SonaV5EvalConfig {
        tier: ctx.prev_tier,
        sample_rate_hz: sr,
        oversample_factor: ctx.cfg.oversample_factor,
        ..SonaV5EvalConfig::default()
    };
    let (ir_prev_l, ir_prev_r) = if single_in || !ctx.cfg.is_stereo {
        let f = eval_v5_model_forward(&cur_no_refl, &imp, &imp, &prev_eval)?;
        (f.out_l, f.out_r)
    } else {
        let fl = eval_v5_model_forward(&cur_no_refl, &imp, &zero, &prev_eval)?;
        let fr = eval_v5_model_forward(&cur_no_refl, &zero, &imp, &prev_eval)?;
        (fl.out_l, fr.out_r)
    };

    let m4_irs = if m_live == 2 && sr <= 100_000.0 {
        let core_m4 = eval_vm_master4x_ir(
            &unity_probe,
            Tier::Lite,
            sr,
            &imp[..CORE_FIR_LEN],
            &imp[..CORE_FIR_LEN],
        );
        let prev_m4 = if single_in || !ctx.cfg.is_stereo {
            eval_vm_master4x_ir(&cur_no_refl, ctx.prev_tier, sr, &imp, &imp)
        } else {
            let l_opt = eval_vm_master4x_ir(&cur_no_refl, ctx.prev_tier, sr, &imp, &zero);
            let r_opt = eval_vm_master4x_ir(&cur_no_refl, ctx.prev_tier, sr, &zero, &imp);
            match (l_opt, r_opt) {
                (Some((ol, _, pdc)), Some((_, or_v, _))) => Some((ol, or_v, pdc)),
                _ => None,
            }
        };
        match (core_m4, prev_m4) {
            (Some((cl, _, cpdc)), Some((pl, pr, ppdc))) => Some((cl, cpdc, pl, pr, ppdc)),
            _ => None,
        }
    } else {
        None
    };

    let center_eff = (IMP_OFFSET + pdc_live) as f64;
    let f_full = 20_200.0_f64.min(0.421 * sr);
    let f_zero = 21_400.0_f64.min(0.446 * sr).max(f_full + 1.0);
    let freqs = &ctx.spec.freqs_hz;
    let n_bins = freqs.len().min(ctx.spec.h_l.len()).min(ctx.spec.h_r.len());
    let mut prev_l_vec = vec![[0.0_f64; 2]; n_bins];
    let mut prev_r_vec = vec![[0.0_f64; 2]; n_bins];
    let target_h_l = ctx.spec.h_l[..n_bins].to_vec();
    let target_h_r = ctx.spec.h_r[..n_bins].to_vec();
    let mut m4_prev_l = vec![[0.0_f64; 2]; if m4_irs.is_some() { n_bins } else { 0 }];
    let mut m4_prev_r = vec![[0.0_f64; 2]; if m4_irs.is_some() { n_bins } else { 0 }];
    let mut m4_tgt_l = vec![[0.0_f64; 2]; if m4_irs.is_some() { n_bins } else { 0 }];
    let mut m4_tgt_r = vec![[0.0_f64; 2]; if m4_irs.is_some() { n_bins } else { 0 }];

    for i in 0..n_bins {
        let f = freqs[i];
        let alpha = if f <= f_full {
            1.0
        } else if f >= f_zero {
            0.0
        } else {
            let t = (f - f_full) / (f_zero - f_full);
            0.5 * (1.0 + (PI * t).cos())
        };
        let w = TAU * f / sr;
        let (dc, ds) = (w.cos(), (-w).sin());

        let [hc_re, hc_im] = eval_dft_bin_at_center(&fwd_core_live.out_l, w, center_eff, dc, ds);
        let [hl_re, hl_im] = eval_dft_bin_at_center(&ir_prev_l, w, center_eff, dc, ds);
        let [hr_re, hr_im] = eval_dft_bin_at_center(&ir_prev_r, w, center_eff, dc, ds);
        let eff_re = (1.0 - alpha) + alpha * hc_re;
        let eff_im = alpha * hc_im;
        let mag_sq = eff_re * eff_re + eff_im * eff_im;
        if mag_sq >= 0.49 {
            prev_l_vec[i] = [
                (hl_re * eff_re + hl_im * eff_im) / mag_sq,
                (hl_im * eff_re - hl_re * eff_im) / mag_sq,
            ];
            prev_r_vec[i] = [
                (hr_re * eff_re + hr_im * eff_im) / mag_sq,
                (hr_im * eff_re - hr_re * eff_im) / mag_sq,
            ];
        } else {
            prev_l_vec[i] = [hl_re, hl_im];
            prev_r_vec[i] = [hr_re, hr_im];
        }

        if let Some((ref cl4, cpdc, ref pl4, ref pr4, ppdc)) = m4_irs {
            let c_m4 = (IMP_OFFSET + cpdc) as f64;
            let p_m4 = (IMP_OFFSET + ppdc) as f64;
            let [hc4_re, hc4_im] = eval_dft_bin_at_center(cl4, w, c_m4, dc, ds);
            let [hl4_re, hl4_im] = eval_dft_bin_at_center(pl4, w, p_m4, dc, ds);
            let [hr4_re, hr4_im] = eval_dft_bin_at_center(pr4, w, p_m4, dc, ds);
            let eff4_re = (1.0 - alpha) + alpha * hc4_re;
            let eff4_im = alpha * hc4_im;
            let mag4_sq = eff4_re * eff4_re + eff4_im * eff4_im;
            let raw_tl = if mag_sq >= 0.49 {
                [
                    target_h_l[i][0] * eff_re - target_h_l[i][1] * eff_im,
                    target_h_l[i][0] * eff_im + target_h_l[i][1] * eff_re,
                ]
            } else {
                target_h_l[i]
            };
            let raw_tr = if mag_sq >= 0.49 {
                [
                    target_h_r[i][0] * eff_re - target_h_r[i][1] * eff_im,
                    target_h_r[i][0] * eff_im + target_h_r[i][1] * eff_re,
                ]
            } else {
                target_h_r[i]
            };
            if mag4_sq >= 0.49 {
                m4_prev_l[i] = [
                    (hl4_re * eff4_re + hl4_im * eff4_im) / mag4_sq,
                    (hl4_im * eff4_re - hl4_re * eff4_im) / mag4_sq,
                ];
                m4_prev_r[i] = [
                    (hr4_re * eff4_re + hr4_im * eff4_im) / mag4_sq,
                    (hr4_im * eff4_re - hr4_re * eff4_im) / mag4_sq,
                ];
                m4_tgt_l[i] = [
                    (raw_tl[0] * eff4_re + raw_tl[1] * eff4_im) / mag4_sq,
                    (raw_tl[1] * eff4_re - raw_tl[0] * eff4_im) / mag4_sq,
                ];
                m4_tgt_r[i] = [
                    (raw_tr[0] * eff4_re + raw_tr[1] * eff4_im) / mag4_sq,
                    (raw_tr[1] * eff4_re - raw_tr[0] * eff4_im) / mag4_sq,
                ];
            } else {
                m4_prev_l[i] = [hl4_re, hl4_im];
                m4_prev_r[i] = [hr4_re, hr4_im];
                m4_tgt_l[i] = raw_tl;
                m4_tgt_r[i] = raw_tr;
            }
        }
    }

    let master = m4_irs.map(|_| Master4xStripsErbMeasurement {
        prev_l: m4_prev_l,
        prev_r: m4_prev_r,
        target_h_l: m4_tgt_l,
        target_h_r: m4_tgt_r,
        master_sr: 2.0 * core_sr,
    });
    Ok(LockedStripsErbMeasurement {
        prev_l: prev_l_vec,
        prev_r: prev_r_vec,
        target_h_l,
        target_h_r,
        core_sr,
        master,
    })
}

/// Fits `tier_new_strip_range(ctx.tier)` coupled `[L_4 -> M_4 -> L_5]` modal strips sequentially
/// on the reflection-deconvolved `2,048`-bin ERB residual `target_h / (1 + T_refl) - cur_strips`.
pub(super) fn fit_residual_modal_strips_erb(
    cand: &mut SonaV5ModelF64,
    pop: &PopulatedReflSlice,
    tier_refl_end: usize,
    meas: &LockedStripsErbMeasurement,
    ctx: &AcousticTierSelectionCtx<'_>,
) -> Result<(), TrainError> {
    let sr = ctx.cfg.sample_rate_hz.max(44_100.0);
    let freqs = &ctx.spec.freqs_hz;
    let n_bins = meas.prev_l.len().min(meas.prev_r.len());
    let g_di = cand.g_di_lr;

    if !pop.wls_range.is_empty() {
        solve_new_refl_gains_erb(
            cand,
            &pop.wls_range,
            tier_refl_end,
            &meas.prev_l[..n_bins],
            &meas.prev_r[..n_bins],
            &meas.target_h_l,
            &meas.target_h_r,
            ctx,
        )?;
    }

    let mut cur_strips_l = meas.prev_l[..n_bins].to_vec();
    let mut cur_strips_r = meas.prev_r[..n_bins].to_vec();
    let mut cur_m4 = meas
        .master
        .as_ref()
        .map(|m| (m.prev_l[..n_bins].to_vec(), m.prev_r[..n_bins].to_vec()));

    let strip_range = tier_new_strip_range(ctx.tier);
    let vf_strips = 1_usize.min(strip_range.len());
    let kautz_strips = strip_range.len().saturating_sub(vf_strips);

    for (local_idx, s_idx) in strip_range.enumerate() {
        if local_idx >= vf_strips {
            let poles = build_broadband_erb_kautz_poles(
                sr,
                meas.core_sr,
                local_idx - vf_strips,
                kautz_strips,
            );
            init_strip_l45_poles_zero_readout(&mut cand.strips[s_idx], &poles);
            continue;
        }
        let (er_l, er_r) =
            eval_sparse_er_at_freqs(&cand.t_reflections[..tier_refl_end], &freqs[..n_bins], sr);
        let mut r_l_vec = vec![[0.0_f64; 2]; n_bins];
        let mut r_r_vec = vec![[0.0_f64; 2]; n_bins];
        let mut rm4_l_vec = vec![[0.0_f64; 2]; if cur_m4.is_some() { n_bins } else { 0 }];
        let mut rm4_r_vec = vec![[0.0_f64; 2]; if cur_m4.is_some() { n_bins } else { 0 }];
        let mut w_res = vec![0.0_f64; n_bins];
        let mut energy_l = 0.0_f64;
        let mut energy_r = 0.0_f64;
        for i in 0..n_bins {
            let el = [1.0 + er_l[i][0], er_l[i][1]];
            let er = [1.0 + er_r[i][0], er_r[i][1]];
            let nl = (el[0] * el[0] + el[1] * el[1]).max(1.0e-3);
            let nr = (er[0] * er[0] + er[1] * er[1]).max(1.0e-3);
            let sl = [meas.target_h_l[i][0] - g_di[0], meas.target_h_l[i][1]];
            let sr_b = [meas.target_h_r[i][0] - g_di[1], meas.target_h_r[i][1]];
            let dec_l = [
                (sl[0] * el[0] + sl[1] * el[1]) / nl,
                (sl[1] * el[0] - sl[0] * el[1]) / nl,
            ];
            let dec_r = [
                (sr_b[0] * er[0] + sr_b[1] * er[1]) / nr,
                (sr_b[1] * er[0] - sr_b[0] * er[1]) / nr,
            ];
            let rl = [dec_l[0] - cur_strips_l[i][0], dec_l[1] - cur_strips_l[i][1]];
            let rr = [dec_r[0] - cur_strips_r[i][0], dec_r[1] - cur_strips_r[i][1]];
            r_l_vec[i] = rl;
            r_r_vec[i] = rr;
            if let (Some(m4), Some((cm4_l, cm4_r))) = (meas.master.as_ref(), cur_m4.as_ref()) {
                let sl4 = [m4.target_h_l[i][0] - g_di[0], m4.target_h_l[i][1]];
                let sr4 = [m4.target_h_r[i][0] - g_di[1], m4.target_h_r[i][1]];
                let dec4_l = [
                    (sl4[0] * el[0] + sl4[1] * el[1]) / nl,
                    (sl4[1] * el[0] - sl4[0] * el[1]) / nl,
                ];
                let dec4_r = [
                    (sr4[0] * er[0] + sr4[1] * er[1]) / nr,
                    (sr4[1] * er[0] - sr4[0] * er[1]) / nr,
                ];
                rm4_l_vec[i] = [dec4_l[0] - cm4_l[i][0], dec4_l[1] - cm4_l[i][1]];
                rm4_r_vec[i] = [dec4_r[0] - cm4_r[i][0], dec4_r[1] - cm4_r[i][1]];
            }
            let w_raw = ctx.spec.weights[i];
            let w_eff = if w_raw > 0.05 {
                w_raw * (0.5 * (nl + nr)).min(4.0)
            } else {
                0.0
            };
            w_res[i] = w_eff;
            let e_ref_l = if cur_m4.is_some() { rm4_l_vec[i] } else { rl };
            let e_ref_r = if cur_m4.is_some() { rm4_r_vec[i] } else { rr };
            energy_l += w_eff * (e_ref_l[0] * e_ref_l[0] + e_ref_l[1] * e_ref_l[1]);
            energy_r += w_eff * (e_ref_r[0] * e_ref_r[0] + e_ref_r[1] * e_ref_r[1]);
        }
        let (r_dom, vf_sr) = if let Some(ref m4) = meas.master {
            if energy_r > energy_l * 1.1 {
                (&rm4_r_vec, m4.master_sr)
            } else {
                (&rm4_l_vec, m4.master_sr)
            }
        } else if energy_r > energy_l * 1.1 {
            (&r_r_vec, meas.core_sr)
        } else {
            (&r_l_vec, meas.core_sr)
        };
        let mut poles = relocate_poles_vector_fitting(
            &freqs[..n_bins],
            r_dom,
            &w_res,
            vf_sr,
            STRIP_POST_S3_MODAL_BIQUADS,
            6,
        );
        // Prevent sub-bin Froissart pole-zero doublets (Q > 6) on deep (-40+ dB) residuals
        // from ringing into silent Zone-0 decay tails after fp16/f32 wire snapping.
        let min_res_df_hz = (2.0 * sr / 8_192.0).max(8.0);
        for p in &mut poles {
            let fc = 2.0_f64.powf(p.log2_fc_hz).clamp(20.0, 0.46 * meas.core_sr);
            let k_floor = (2.0 * min_res_df_hz / fc).clamp(0.18, 0.80);
            p.log2_fc_hz = fc.log2();
            p.k = p.k.max(k_floor);
            p.g = (PI * fc / meas.core_sr).tan();
        }
        let master_w = tier_acoustic_master_weight(ctx.tier);
        let m4_arg = meas.master.as_ref().map(|m4| DualModeMasterTarget {
            target_l: rm4_l_vec.as_slice(),
            target_r: rm4_r_vec.as_slice(),
            master_sr_hz: m4.master_sr,
            master_weight: master_w,
        });
        let sol = solve_coupled_modal_and_g0_dual_erb(
            &poles,
            &freqs[..n_bins],
            &r_l_vec,
            &r_r_vec,
            m4_arg,
            &w_res,
            meas.core_sr,
            ctx.cfg.ridge_rel.max(1.0e-7),
        )?;
        set_strip_unity_passthrough(&mut cand.strips[s_idx]);
        project_coupled_modal_into_strip_l45(&mut cand.strips[s_idx], sol.g0_lr, &sol.biquads);
        snap_tier_to_exact_wire(cand, ctx.tier)?;

        let (dl, dr) = eval_wire_snapped_l45_strip_at_freqs(
            &cand.strips[s_idx],
            &freqs[..n_bins],
            meas.core_sr,
        );
        for i in 0..n_bins {
            cur_strips_l[i][0] += dl[i][0];
            cur_strips_l[i][1] += dl[i][1];
            cur_strips_r[i][0] += dr[i][0];
            cur_strips_r[i][1] += dr[i][1];
        }
        if let (Some(m4), Some((cm4_l, cm4_r))) = (meas.master.as_ref(), cur_m4.as_mut()) {
            let (dl4, dr4) = eval_wire_snapped_l45_strip_at_freqs(
                &cand.strips[s_idx],
                &freqs[..n_bins],
                m4.master_sr,
            );
            for i in 0..n_bins {
                cm4_l[i][0] += dl4[i][0];
                cm4_l[i][1] += dl4[i][1];
                cm4_r[i][0] += dr4[i][0];
                cm4_r[i][1] += dr4[i][1];
            }
        }
        if !pop.wls_range.is_empty() {
            solve_new_refl_gains_erb(
                cand,
                &pop.wls_range,
                tier_refl_end,
                &cur_strips_l,
                &cur_strips_r,
                &meas.target_h_l,
                &meas.target_h_r,
                ctx,
            )?;
        }
    }
    solve_tier_l45_modal_readouts_time_domain(cand, ctx)?;
    Ok(())
}
