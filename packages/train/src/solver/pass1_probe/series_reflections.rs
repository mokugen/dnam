//! Post-`Op-T` onset-decoupled `[Kautz + FIR]` joint fitting and alternating series feed-forward
//! reflection deconvolution refinement (`ref[train.pipeline.physics-probe]`).

mod feedforward;

pub(super) use feedforward::try_accept_series_ff_reflections;

use super::super::model::{KautzPairF64, NUM_FIR_TAPS_ULTRA};
use super::super::pass2_opt::adjoints::kautz_host_onset_delay;
use super::kautz_fit::{
    KautzFitInputs, append_log_octave_h2_candidates, audible_kautz_theta_bounds,
    fit_joint_kautz_bank, poles_too_close, synth_kautz_unit_mode,
};
use super::kautz_varpro::{
    VarProPoleConfig, refine_kautz_poles_kaufman_varpro, select_multiregime_blocks,
};
use super::steiglitz_mcbride::steiglitz_mcbride_poles as extract_sm_poles;
use super::zoh_conv::{
    eval_48k_fir_at_rate, eval_48k_fir_output_at_rate, fit_48k_fir_taps_at_rate,
    kautz_48k_zoh_to_host,
};

const MAX_ALT_DECONV_ITERS: usize = 5;
const ALT_CONVERGE_TOL: f64 = 2.0e-3;
const _: () = assert!(MAX_ALT_DECONV_ITERS >= 3 && ALT_CONVERGE_TOL > 0.0);

#[derive(Clone, Copy, Debug)]
pub(super) struct KautzFirFitConfig {
    pub sample_rate_hz: f64,
    pub fir_n: usize,
    pub k_cap: usize,
    pub start: usize,
    pub tgt_tot_e: f64,
    pub r_max_phys: f64,
    pub use_varpro: bool,
}

pub(super) struct KautzFirFitResult {
    pub kautz: Vec<KautzPairF64>,
    pub fir_l: [f64; NUM_FIR_TAPS_ULTRA],
    pub fir_r: [f64; NUM_FIR_TAPS_ULTRA],
    pub res_l: Vec<f64>,
    pub res_r: Vec<f64>,
    pub res_tot_e: f64,
}

type KautzBankTuple = (Vec<KautzPairF64>, Vec<f64>, Vec<f64>);

struct PriorKautzFit {
    kautz: Vec<KautzPairF64>,
    res_l: Vec<f64>,
    res_r: Vec<f64>,
    err: f64,
}

struct Stage12FitResult {
    ref_fit: Option<PriorKautzFit>,
    full_fit: Option<PriorKautzFit>,
    locked_poles: Vec<(f64, f64)>,
    lock_lite: usize,
    lock_full: usize,
}

struct OnsetTargets<'a> {
    input_l: &'a [f64],
    input_r: &'a [f64],
    tgt_l: &'a [f64],
    tgt_r: &'a [f64],
    res_16_l: &'a [f64],
    res_16_r: &'a [f64],
    res_16_tot_e: f64,
    fir_onset_n: usize,
    start16: usize,
    n: usize,
}

fn eval_pair_energy(l: &[f64], r: &[f64], start: usize, end: usize) -> f64 {
    l[start..end]
        .iter()
        .zip(&r[start..end])
        .map(|(a, b)| a * a + b * b)
        .sum()
}

fn fit_stage1_and_stage2_varpro(t: &OnsetTargets<'_>, cfg: KautzFirFitConfig) -> Stage12FitResult {
    let k_lite = cfg.k_cap.min(8);
    let lite_poles =
        if cfg.use_varpro && t.res_16_tot_e > 1.0e-5 * cfg.tgt_tot_e && k_lite >= 1 && t.n >= 128 {
            refine_kautz_poles_kaufman_varpro(
                &t.input_l[..t.n],
                &t.input_r[..t.n],
                &t.tgt_l[..t.n],
                &t.tgt_r[..t.n],
                VarProPoleConfig {
                    sample_rate_hz: cfg.sample_rate_hz,
                    fir_onset_n: t.fir_onset_n,
                    start: t.start16,
                    k_ref: k_lite,
                    r_max: cfg.r_max_phys,
                    max_lm_iters: 24,
                },
                &[],
            )
        } else {
            Vec::new()
        };
    let ref_fit = if !lite_poles.is_empty() {
        let (acc, rl, rr) = fit_joint_kautz_bank(&KautzFitInputs {
            candidates: &lite_poles,
            input_l: &t.input_l[..t.n],
            input_r: &t.input_r[..t.n],
            res_in_l: t.res_16_l,
            res_in_r: t.res_16_r,
            start: t.start16,
            k_limit: cfg.k_cap.min(lite_poles.len()),
            sample_rate_hz: cfg.sample_rate_hz,
            r_max: cfg.r_max_phys,
            lock_prefix_lens: [0, 0],
        });
        let err = eval_pair_energy(&rl, &rr, t.start16, t.n);
        (!acc.is_empty()).then_some(PriorKautzFit {
            kautz: acc,
            res_l: rl,
            res_r: rr,
            err,
        })
    } else {
        None
    };

    let mut locked_poles = lite_poles.clone();
    let lock_lite = locked_poles.len().min(8);
    let k_ext = cfg.k_cap.min(12).saturating_sub(lock_lite).min(4);
    let mut full_fit = None;
    if cfg.use_varpro && k_ext >= 1 && t.n >= 128 {
        let (s1_rl, s1_rr) = ref_fit
            .as_ref()
            .map_or((t.res_16_l, t.res_16_r), |rf| (&rf.res_l, &rf.res_r));
        let s1_e = eval_pair_energy(s1_rl, s1_rr, t.start16, t.n);
        if s1_e > 1.0e-5 * cfg.tgt_tot_e {
            let ext_poles = refine_kautz_poles_kaufman_varpro(
                &t.input_l[..t.n],
                &t.input_r[..t.n],
                s1_rl,
                s1_rr,
                VarProPoleConfig {
                    sample_rate_hz: cfg.sample_rate_hz,
                    fir_onset_n: t.fir_onset_n,
                    start: t.start16,
                    k_ref: k_ext,
                    r_max: cfg.r_max_phys,
                    max_lm_iters: 16,
                },
                &lite_poles,
            );
            for (r, th) in ext_poles {
                if locked_poles.len() < cfg.k_cap.min(12)
                    && !locked_poles
                        .iter()
                        .any(|&(pr, pt)| poles_too_close(pr, pt, r, th))
                {
                    locked_poles.push((r, th));
                }
            }
        }
    }
    let lock_full = locked_poles.len().min(12);
    if lock_full > lock_lite {
        let (acc2, rl2, rr2) = fit_joint_kautz_bank(&KautzFitInputs {
            candidates: &locked_poles,
            input_l: &t.input_l[..t.n],
            input_r: &t.input_r[..t.n],
            res_in_l: t.res_16_l,
            res_in_r: t.res_16_r,
            start: t.start16,
            k_limit: lock_full,
            sample_rate_hz: cfg.sample_rate_hz,
            r_max: cfg.r_max_phys,
            lock_prefix_lens: [lock_lite, lock_full],
        });
        let err2 = eval_pair_energy(&rl2, &rr2, t.start16, t.n);
        if !acc2.is_empty() {
            full_fit = Some(PriorKautzFit {
                kautz: acc2,
                res_l: rl2,
                res_r: rr2,
                err: err2,
            });
        }
    }
    Stage12FitResult {
        ref_fit,
        full_fit,
        locked_poles,
        lock_lite,
        lock_full,
    }
}

fn fit_stage3_sm_and_log_kautz(
    t: &OnsetTargets<'_>,
    cfg: KautzFirFitConfig,
    best_prior: Option<&PriorKautzFit>,
    locked_poles: Vec<(f64, f64)>,
    lock_lite: usize,
    lock_full: usize,
) -> KautzBankTuple {
    let (sm_res_l, sm_res_r) = best_prior.map_or((t.res_16_l, t.res_16_r), |p| {
        (p.res_l.as_slice(), p.res_r.as_slice())
    });
    let blocks = select_multiregime_blocks(sm_res_l, sm_res_r, t.start16, 16_384);
    let (sm_s, sm_e) = blocks
        .iter()
        .copied()
        .max_by(|&(s1, e1), &(s2, e2)| {
            eval_pair_energy(sm_res_l, sm_res_r, s1, e1)
                .total_cmp(&eval_pair_energy(sm_res_l, sm_res_r, s2, e2))
        })
        .unwrap_or((t.start16, t.n.min(t.start16 + 16_384)));
    let sm_len = sm_e.min(sm_s + 16_384);
    let onset_host = kautz_host_onset_delay(t.fir_onset_n.min(16) as u16, cfg.sample_rate_hz);
    let sm_in_s = sm_s.saturating_sub(onset_host);
    let sm_in_e = sm_in_s + sm_len.saturating_sub(sm_s);
    let sm_res_l_e: f64 = sm_res_l[sm_s..sm_len].iter().map(|v| v * v).sum();
    let sm_res_r_e: f64 = sm_res_r[sm_s..sm_len].iter().map(|v| v * v).sum();

    let (th_min, th_max) = audible_kautz_theta_bounds(cfg.sample_rate_hz);
    let mut poles = locked_poles;
    let mut sm_poles = Vec::new();
    if sm_res_l_e > 1.0e-6 * cfg.tgt_tot_e && sm_len > sm_s + 24 {
        sm_poles.extend(extract_sm_poles(
            &t.input_l[sm_in_s..sm_in_e],
            &sm_res_l[sm_s..sm_len],
            16,
            4,
        ));
    }
    if sm_res_r_e > 1.0e-6 * cfg.tgt_tot_e && sm_len > sm_s + 24 {
        sm_poles.extend(extract_sm_poles(
            &t.input_r[sm_in_s..sm_in_e],
            &sm_res_r[sm_s..sm_len],
            16,
            4,
        ));
    }
    sm_poles.sort_by(|x, y| y.0.total_cmp(&x.0));
    for (r, th) in sm_poles {
        if r <= cfg.r_max_phys
            && th > th_min
            && th < th_max
            && !poles.iter().any(|&(pr, pt)| poles_too_close(pr, pt, r, th))
        {
            poles.push((r, th));
        }
    }
    if poles.is_empty() || t.res_16_tot_e > 1.0e-5 * cfg.tgt_tot_e {
        append_log_octave_h2_candidates(&mut poles, cfg.sample_rate_hz, cfg.k_cap);
    }

    let (bank_k, bank_rl, bank_rr) = fit_joint_kautz_bank(&KautzFitInputs {
        candidates: &poles,
        input_l: &t.input_l[..t.n],
        input_r: &t.input_r[..t.n],
        res_in_l: t.res_16_l,
        res_in_r: t.res_16_r,
        start: t.start16,
        k_limit: cfg.k_cap,
        sample_rate_hz: cfg.sample_rate_hz,
        r_max: cfg.r_max_phys,
        lock_prefix_lens: [lock_lite, lock_full],
    });
    let bank_e = eval_pair_energy(&bank_rl, &bank_rr, t.start16, t.n);
    if let Some(best) = best_prior
        && (best.err <= bank_e * 1.02 || bank_k.is_empty())
    {
        (best.kautz.clone(), best.res_l.clone(), best.res_r.clone())
    } else {
        (bank_k, bank_rl, bank_rr)
    }
}

fn try_joint_onset_fir_kautz_refine(
    t: &OnsetTargets<'_>,
    cfg: KautzFirFitConfig,
    fir_l: &[f64; NUM_FIR_TAPS_ULTRA],
    fir_r: &[f64; NUM_FIR_TAPS_ULTRA],
    final_kautz: &[KautzPairF64],
    old_e: f64,
) -> Option<KautzFirFitResult> {
    let n = t.n;
    let onset_host = kautz_host_onset_delay(16, cfg.sample_rate_hz);
    let mut onset_x_l = vec![0.0_f64; n];
    let mut onset_x_r = vec![0.0_f64; n];
    if n > onset_host {
        onset_x_l[onset_host..n].copy_from_slice(&t.input_l[..(n - onset_host)]);
        onset_x_r[onset_host..n].copy_from_slice(&t.input_r[..(n - onset_host)]);
    }
    let res_no_onset_l = eval_48k_fir_at_rate(
        &t.input_l[..n],
        &t.tgt_l[..n],
        fir_l,
        t.fir_onset_n,
        cfg.sample_rate_hz,
    );
    let res_no_onset_r = eval_48k_fir_at_rate(
        &t.input_r[..n],
        &t.tgt_r[..n],
        fir_r,
        t.fir_onset_n,
        cfg.sample_rate_hz,
    );
    let poles_cur: Vec<(f64, f64)> = final_kautz
        .iter()
        .map(|p| kautz_48k_zoh_to_host(p.r_low, p.theta, cfg.sample_rate_hz))
        .collect();
    let (re_k, re_rl, re_rr) = fit_joint_kautz_bank(&KautzFitInputs {
        candidates: &poles_cur,
        input_l: &t.input_l[..n],
        input_r: &t.input_r[..n],
        res_in_l: &res_no_onset_l,
        res_in_r: &res_no_onset_r,
        start: t.start16,
        k_limit: final_kautz.len(),
        sample_rate_hz: cfg.sample_rate_hz,
        r_max: cfg.r_max_phys,
        lock_prefix_lens: [final_kautz.len().min(8), final_kautz.len().min(12)],
    });
    let _ = (re_rl, re_rr);
    if re_k.is_empty() {
        return None;
    }
    let mut k_sum_l = vec![0.0_f64; n];
    let mut k_sum_r = vec![0.0_f64; n];
    for p in &re_k {
        let (r_h, th_h) = kautz_48k_zoh_to_host(p.r_low, p.theta, cfg.sample_rate_hz);
        let (mr_l, mi_l) = synth_kautz_unit_mode(r_h, th_h, &onset_x_l);
        let (mr_r, mi_r) = synth_kautz_unit_mode(r_h, th_h, &onset_x_r);
        let bg_h = (1.0 - r_h * r_h).clamp(1.0e-4, 1.0).sqrt();
        let sc = 2.0 * bg_h;
        for i in 0..n {
            k_sum_l[i] += sc * (p.c_re_l * mr_l[i] - p.c_im_l * mi_l[i]);
            k_sum_r[i] += sc * (p.c_re_r * mr_r[i] - p.c_im_r * mi_r[i]);
        }
    }
    let sub_l: Vec<f64> = (0..n).map(|i| t.tgt_l[i] - k_sum_l[i]).collect();
    let sub_r: Vec<f64> = (0..n).map(|i| t.tgt_r[i] - k_sum_r[i]).collect();
    let new_fir_l = fit_48k_fir_taps_at_rate(
        &t.input_l[..n],
        &sub_l,
        cfg.fir_n,
        cfg.start,
        cfg.sample_rate_hz,
    );
    let new_fir_r = fit_48k_fir_taps_at_rate(
        &t.input_r[..n],
        &sub_r,
        cfg.fir_n,
        cfg.start,
        cfg.sample_rate_hz,
    );
    let new_res_l = eval_48k_fir_at_rate(
        &t.input_l[..n],
        &sub_l,
        &new_fir_l,
        cfg.fir_n,
        cfg.sample_rate_hz,
    );
    let new_res_r = eval_48k_fir_at_rate(
        &t.input_r[..n],
        &sub_r,
        &new_fir_r,
        cfg.fir_n,
        cfg.sample_rate_hz,
    );
    let new_e = eval_pair_energy(&new_res_l, &new_res_r, cfg.start, n);
    (new_e.is_finite() && new_e < old_e).then_some(KautzFirFitResult {
        kautz: re_k,
        fir_l: new_fir_l,
        fir_r: new_fir_r,
        res_l: new_res_l,
        res_r: new_res_r,
        res_tot_e: new_e,
    })
}

pub(super) fn fit_kautz_and_fir_on_targets(
    input_l: &[f64],
    input_r: &[f64],
    tgt_l: &[f64],
    tgt_r: &[f64],
    cfg: KautzFirFitConfig,
) -> KautzFirFitResult {
    let n = input_l
        .len()
        .min(input_r.len())
        .min(tgt_l.len())
        .min(tgt_r.len());
    let fir_only_l = fit_48k_fir_taps_at_rate(
        &input_l[..n],
        &tgt_l[..n],
        cfg.fir_n,
        cfg.start,
        cfg.sample_rate_hz,
    );
    let fir_only_r = fit_48k_fir_taps_at_rate(
        &input_r[..n],
        &tgt_r[..n],
        cfg.fir_n,
        cfg.start,
        cfg.sample_rate_hz,
    );
    let res_only_l = eval_48k_fir_at_rate(
        &input_l[..n],
        &tgt_l[..n],
        &fir_only_l,
        cfg.fir_n,
        cfg.sample_rate_hz,
    );
    let res_only_r = eval_48k_fir_at_rate(
        &input_r[..n],
        &tgt_r[..n],
        &fir_only_r,
        cfg.fir_n,
        cfg.sample_rate_hz,
    );
    let res_only_e = eval_pair_energy(&res_only_l, &res_only_r, cfg.start, n);
    if cfg.k_cap == 0 {
        return KautzFirFitResult {
            kautz: Vec::new(),
            fir_l: fir_only_l,
            fir_r: fir_only_r,
            res_l: res_only_l,
            res_r: res_only_r,
            res_tot_e: res_only_e,
        };
    }
    let fir_onset_n = cfg.fir_n.min(16);
    let onset_host = kautz_host_onset_delay(fir_onset_n as u16, cfg.sample_rate_hz);
    let start16 = cfg.start.max(onset_host).min(n / 2);
    let onset_fir_l = fit_48k_fir_taps_at_rate(
        &input_l[..n],
        &tgt_l[..n],
        fir_onset_n,
        start16,
        cfg.sample_rate_hz,
    );
    let onset_fir_r = fit_48k_fir_taps_at_rate(
        &input_r[..n],
        &tgt_r[..n],
        fir_onset_n,
        start16,
        cfg.sample_rate_hz,
    );
    let res_16_l = eval_48k_fir_at_rate(
        &input_l[..n],
        &tgt_l[..n],
        &onset_fir_l,
        fir_onset_n,
        cfg.sample_rate_hz,
    );
    let res_16_r = eval_48k_fir_at_rate(
        &input_r[..n],
        &tgt_r[..n],
        &onset_fir_r,
        fir_onset_n,
        cfg.sample_rate_hz,
    );
    let res_16_tot_e = eval_pair_energy(&res_16_l, &res_16_r, start16, n);
    let onset_tgt = OnsetTargets {
        input_l,
        input_r,
        tgt_l,
        tgt_r,
        res_16_l: &res_16_l,
        res_16_r: &res_16_r,
        res_16_tot_e,
        fir_onset_n,
        start16,
        n,
    };

    let s12 = fit_stage1_and_stage2_varpro(&onset_tgt, cfg);
    let early_exit_frac = if cfg.k_cap <= 8 { 0.015 } else { 1.0e-4 };
    let (accepted_kautz, res_after_k_l, res_after_k_r) = if let Some(rf) = &s12.ref_fit
        && rf.err < early_exit_frac * res_16_tot_e
    {
        (rf.kautz.clone(), rf.res_l.clone(), rf.res_r.clone())
    } else if let Some(ff) = &s12.full_fit
        && ff.err < early_exit_frac * res_16_tot_e
    {
        (ff.kautz.clone(), ff.res_l.clone(), ff.res_r.clone())
    } else {
        let best_prior = match (&s12.ref_fit, &s12.full_fit) {
            (Some(r1), Some(r2)) => Some(if r2.err <= r1.err { r2 } else { r1 }),
            (Some(r1), None) => Some(r1),
            (None, Some(r2)) => Some(r2),
            (None, None) => None,
        };
        fit_stage3_sm_and_log_kautz(
            &onset_tgt,
            cfg,
            best_prior,
            s12.locked_poles,
            s12.lock_lite,
            s12.lock_full,
        )
    };

    let fl_16_vec =
        eval_48k_fir_output_at_rate(&input_l[..n], &onset_fir_l, fir_onset_n, cfg.sample_rate_hz);
    let fr_16_vec =
        eval_48k_fir_output_at_rate(&input_r[..n], &onset_fir_r, fir_onset_n, cfg.sample_rate_hz);
    let tgt_for_fir_l: Vec<f64> = (0..n).map(|t| res_after_k_l[t] + fl_16_vec[t]).collect();
    let tgt_for_fir_r: Vec<f64> = (0..n).map(|t| res_after_k_r[t] + fr_16_vec[t]).collect();

    let fir_l = fit_48k_fir_taps_at_rate(
        &input_l[..n],
        &tgt_for_fir_l,
        cfg.fir_n,
        cfg.start,
        cfg.sample_rate_hz,
    );
    let fir_r = fit_48k_fir_taps_at_rate(
        &input_r[..n],
        &tgt_for_fir_r,
        cfg.fir_n,
        cfg.start,
        cfg.sample_rate_hz,
    );
    let res_l = eval_48k_fir_at_rate(
        &input_l[..n],
        &tgt_for_fir_l,
        &fir_l,
        cfg.fir_n,
        cfg.sample_rate_hz,
    );
    let res_r = eval_48k_fir_at_rate(
        &input_r[..n],
        &tgt_for_fir_r,
        &fir_r,
        cfg.fir_n,
        cfg.sample_rate_hz,
    );
    let res_tot_e = eval_pair_energy(&res_l, &res_r, cfg.start, n);

    let cand = if cfg.use_varpro
        && !accepted_kautz.is_empty()
        && cfg.fir_n > 16
        && let Some(refined) = try_joint_onset_fir_kautz_refine(
            &onset_tgt,
            cfg,
            &fir_l,
            &fir_r,
            &accepted_kautz,
            res_tot_e,
        ) {
        refined
    } else {
        KautzFirFitResult {
            kautz: accepted_kautz,
            fir_l,
            fir_r,
            res_l,
            res_r,
            res_tot_e,
        }
    };

    if cfg.fir_n > 16 && !cand.kautz.is_empty() {
        let net_thresh = if cfg.fir_n >= 64 { 0.94 } else { 0.99 };
        if !cand.res_tot_e.is_finite()
            || (res_only_e > 0.01 * cfg.tgt_tot_e && cand.res_tot_e > res_only_e * net_thresh)
        {
            return KautzFirFitResult {
                kautz: Vec::new(),
                fir_l: fir_only_l,
                fir_r: fir_only_r,
                res_l: res_only_l,
                res_r: res_only_r,
                res_tot_e: res_only_e,
            };
        }
    }
    cand
}

#[cfg(test)]
mod tests {
    use super::super::op_t_seed::OpTSeedOutcome;
    use super::*;

    #[test]
    fn test_fit_kautz_parsimony_rejects_spurious_modes_on_short_ir_tanh() {
        let sr = 48_000.0_f64;
        let n = 16_384_usize;
        let mut x = vec![0.0_f64; n];
        let mut y_nl = vec![0.0_f64; n];
        let mut y_lin = vec![0.0_f64; n];
        let a = (-core::f64::consts::TAU * 1_000.0 / sr).exp();
        let mut lp_state = 0.0_f64;
        for t in 0..n {
            let sec = (t as f64) / sr;
            let amp = if t < n / 3 {
                0.15
            } else if t < (2 * n) / 3 {
                0.55
            } else {
                1.0
            };
            let s = amp
                * (0.45 * (core::f64::consts::TAU * 110.0 * sec).sin()
                    + 0.35 * (core::f64::consts::TAU * 430.0 * sec + 0.7).cos()
                    + 0.20 * (core::f64::consts::TAU * 1_750.0 * sec + 1.3).sin());
            x[t] = s;
            lp_state = (1.0 - a) * s + a * lp_state;
            y_lin[t] = lp_state;
            y_nl[t] = (3.0 * lp_state).tanh();
        }

        let start = 128_usize;
        let fir_only_l = fit_48k_fir_taps_at_rate(&x, &y_nl, 128, start, sr);
        let res_only_l = eval_48k_fir_at_rate(&x, &y_nl, &fir_only_l, 128, sr);
        let res_only_e = eval_pair_energy(&res_only_l, &res_only_l, start, n);
        let tgt_nl_e = eval_pair_energy(&y_nl, &y_nl, start, n);
        let fit_nl = fit_kautz_and_fir_on_targets(
            &x,
            &x,
            &y_nl,
            &y_nl,
            KautzFirFitConfig {
                sample_rate_hz: sr,
                fir_n: 128,
                k_cap: 32,
                start,
                tgt_tot_e: tgt_nl_e,
                r_max_phys: 0.9992,
                use_varpro: true,
            },
        );
        assert!(
            fit_nl.kautz.is_empty(),
            "short-IR tanh(3x) must reject spurious Kautz modes, got {}",
            fit_nl.kautz.len()
        );
        assert!(
            (fit_nl.res_tot_e - res_only_e).abs() <= 1.0e-12 * res_only_e.max(1.0),
            "expected FIR_128-only residual {} vs got {}",
            res_only_e,
            fit_nl.res_tot_e
        );

        let tgt_lin_e = eval_pair_energy(&y_lin, &y_lin, start, n);
        let fit_lin = fit_kautz_and_fir_on_targets(
            &x,
            &x,
            &y_lin,
            &y_lin,
            KautzFirFitConfig {
                sample_rate_hz: sr,
                fir_n: 128,
                k_cap: 32,
                start,
                tgt_tot_e: tgt_lin_e,
                r_max_phys: 0.9992,
                use_varpro: true,
            },
        );
        assert!(
            fit_lin.res_tot_e <= 1.0e-5 * tgt_lin_e,
            "short-IR linear target must stay <= 1e-5 * tgt_lin_e ({}), got {}",
            tgt_lin_e,
            fit_lin.res_tot_e
        );
    }

    #[test]
    fn test_fit_kautz_fir_and_series_reflection_deconv() {
        let sr = 48_000.0_f64;
        let n = 4_096_usize;
        let mut x = vec![0.0_f64; n];
        let mut s = 0x1357_9BDF_u64;
        for v in &mut x {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *v = ((s >> 40) as f64) / ((1_u64 << 24) as f64) * 2.0 - 1.0;
        }
        let mut b_y = vec![0.0_f64; n];
        let (mut z1, mut z2) = (0.0_f64, 0.0_f64);
        let r = 0.92_f64;
        let th = core::f64::consts::TAU * 600.0 / sr;
        let a1 = 2.0 * r * th.cos();
        let a2 = r * r;
        for t in 0..n {
            let fir = 0.7 * x[t] - if t >= 2 { 0.3 * x[t - 2] } else { 0.0 };
            let m = x[t] + a1 * z1 - a2 * z2;
            z2 = z1;
            z1 = m;
            b_y[t] = fir + 0.15 * m;
        }
        let tgt_e = eval_pair_energy(&b_y, &b_y, 64, n);
        let cfg = KautzFirFitConfig {
            sample_rate_hz: sr,
            fir_n: 32,
            k_cap: 8,
            start: 64,
            tgt_tot_e: tgt_e,
            r_max_phys: 0.98,
            use_varpro: true,
        };
        let fit = fit_kautz_and_fir_on_targets(&x, &x, &b_y, &b_y, cfg);
        assert!(fit.res_tot_e < 0.05 * tgt_e, "res_e={}", fit.res_tot_e);
        assert!(!fit.kautz.is_empty());

        let mut mod_out = OpTSeedOutcome {
            dominant_delay_samples: 0.0,
            estimated_loop_gain: 0.0,
            incoherent_echo_only_soft_seed: false,
            mod_detected: true,
            tgt_subtracted: false,
            tgt_no_opt_l: b_y.clone(),
            tgt_no_opt_r: b_y.clone(),
        };
        assert!(
            try_accept_series_ff_reflections(&x, &x, &b_y, &b_y, &mod_out, &fit, cfg).is_none()
        );

        let lag = 72_usize;
        let mut y_ref = b_y.clone();
        for t in lag..n {
            y_ref[t] += 0.45 * b_y[t - lag];
        }
        mod_out.mod_detected = false;
        mod_out.tgt_no_opt_l = y_ref.clone();
        mod_out.tgt_no_opt_r = y_ref.clone();
        let base_e = eval_pair_energy(&y_ref, &y_ref, 64, n);
        let ref_cfg = KautzFirFitConfig {
            tgt_tot_e: base_e,
            ..cfg
        };
        let base_fit = fit_kautz_and_fir_on_targets(&x, &x, &y_ref, &y_ref, ref_cfg);
        let acc =
            try_accept_series_ff_reflections(&x, &x, &y_ref, &y_ref, &mod_out, &base_fit, ref_cfg)
                .expect("lag 72 reflection must accept");
        assert!((acc.delay_samp - (lag as f64)).abs() < 1.0);
        assert!(acc.res_tot_e < 0.5 * base_fit.res_tot_e);
    }
}
