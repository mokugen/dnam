//! Alternating series feed-forward `Op-T` reflection deconvolution refinement
//! (`ref[train.pipeline.physics-probe]`).

use super::super::super::model::{KautzPairF64, NUM_FIR_TAPS_ULTRA, TransportQuadF64};
use super::super::super::pass2_opt::op_t_quad::eval_op_t_quad_stereo_with_wet_dc_and_adjoint;
use super::super::op_t_seed::OpTSeedOutcome;
use super::super::op_t_seed::reflections::{
    FeedforwardQuadLsInputs, PASSIVE_FF_DC_POLE_F64, causal_invert_feedforward_op_t,
    seed_series_feedforward_reflections, solve_feedforward_quad_ls,
};
use super::{
    ALT_CONVERGE_TOL, KautzFirFitConfig, KautzFirFitResult, MAX_ALT_DECONV_ITERS,
    fit_kautz_and_fir_on_targets,
};

fn eval_series_ff_quad_residual_energy(
    b_l: &[f64],
    b_r: &[f64],
    tgt_l: &[f64],
    tgt_r: &[f64],
    tq: &TransportQuadF64,
    sample_rate_hz: f64,
    start: usize,
) -> f64 {
    let n = b_l.len().min(b_r.len()).min(tgt_l.len()).min(tgt_r.len());
    let (wl, wr, _) = eval_op_t_quad_stereo_with_wet_dc_and_adjoint(
        &b_l[..n],
        &b_r[..n],
        tq,
        sample_rate_hz,
        None,
        PASSIVE_FF_DC_POLE_F64,
    );
    (start..n)
        .map(|t| {
            let dl = tgt_l[t] - (b_l[t] + wl[t]);
            let dr = tgt_r[t] - (b_r[t] + wr[t]);
            dl * dl + dr * dr
        })
        .sum()
}

pub(in crate::solver::pass1_probe) struct AcceptedSeriesReflections {
    pub kautz: Vec<KautzPairF64>,
    pub fir_l: [f64; NUM_FIR_TAPS_ULTRA],
    pub fir_r: [f64; NUM_FIR_TAPS_ULTRA],
    pub res_tot_e: f64,
    pub ff_quad: TransportQuadF64,
    pub delay_samp: f64,
}

struct AltDeconvState<'a> {
    input_l: &'a [f64],
    input_r: &'a [f64],
    target_l: &'a [f64],
    target_r: &'a [f64],
    ff_quad: &'a mut TransportQuadF64,
    deconv_l: &'a mut Vec<f64>,
    deconv_r: &'a mut Vec<f64>,
    cand_lite: &'a mut KautzFirFitResult,
}

fn run_alternating_deconv_loop(
    deconv_lite_cfg: KautzFirFitConfig,
    start: usize,
    sample_rate_hz: f64,
    st: &mut AltDeconvState<'_>,
) {
    let n = st.input_l.len();
    let lags_l: Vec<f64> = [0_usize, 2]
        .into_iter()
        .filter(|&lane| st.ff_quad.input_gains[lane] > 0.0)
        .map(|lane| st.ff_quad.delay_samples[lane])
        .collect();
    let lags_r: Vec<f64> = [1_usize, 3]
        .into_iter()
        .filter(|&lane| st.ff_quad.input_gains[lane] > 0.0)
        .map(|lane| st.ff_quad.delay_samples[lane])
        .collect();

    for _alt in 0..MAX_ALT_DECONV_ITERS {
        let pol_b_l: Vec<f64> = (0..n)
            .map(|t| st.deconv_l[t] - st.cand_lite.res_l[t])
            .collect();
        let pol_b_r: Vec<f64> = (0..n)
            .map(|t| st.deconv_r[t] - st.cand_lite.res_r[t])
            .collect();
        let Some((polished_tq, _)) = solve_feedforward_quad_ls(&FeedforwardQuadLsInputs {
            b_l: &pol_b_l,
            b_r: &pol_b_r,
            target_l: &st.target_l[..n],
            target_r: &st.target_r[..n],
            start,
            sample_rate_hz,
            lags_l: &lags_l,
            lags_r: &lags_r,
        }) else {
            break;
        };
        let max_delta = (0..4)
            .map(|lane| {
                (polished_tq.wet_tap_l[lane] - st.ff_quad.wet_tap_l[lane])
                    .abs()
                    .max((polished_tq.wet_tap_r[lane] - st.ff_quad.wet_tap_r[lane]).abs())
            })
            .fold(0.0_f64, f64::max);
        let Some((pol_deconv_l, pol_deconv_r)) = causal_invert_feedforward_op_t(
            &st.target_l[..n],
            &st.target_r[..n],
            &polished_tq,
            sample_rate_hz,
        ) else {
            break;
        };
        *st.ff_quad = polished_tq;
        *st.deconv_l = pol_deconv_l;
        *st.deconv_r = pol_deconv_r;
        *st.cand_lite = fit_kautz_and_fir_on_targets(
            &st.input_l[..n],
            &st.input_r[..n],
            st.deconv_l,
            st.deconv_r,
            deconv_lite_cfg,
        );
        if max_delta <= ALT_CONVERGE_TOL {
            break;
        }
    }
}

pub(in crate::solver::pass1_probe) fn try_accept_series_ff_reflections(
    input_l: &[f64],
    input_r: &[f64],
    target_l: &[f64],
    target_r: &[f64],
    op_t_out: &OpTSeedOutcome,
    base_ultra: &KautzFirFitResult,
    cfg: KautzFirFitConfig,
) -> Option<AcceptedSeriesReflections> {
    if op_t_out.mod_detected {
        return None;
    }
    let n = input_l
        .len()
        .min(input_r.len())
        .min(target_l.len())
        .min(target_r.len());
    let lite_fir_n = cfg.fir_n.min(32);
    let lite_k_cap = cfg.k_cap.min(8);
    let same_as_ultra = lite_fir_n == cfg.fir_n && lite_k_cap == cfg.k_cap;
    let lite_cfg = KautzFirFitConfig {
        fir_n: lite_fir_n,
        k_cap: lite_k_cap,
        use_varpro: false,
        ..cfg
    };
    let base_lite_owned = (!same_as_ultra).then(|| {
        fit_kautz_and_fir_on_targets(
            &input_l[..n],
            &input_r[..n],
            &op_t_out.tgt_no_opt_l,
            &op_t_out.tgt_no_opt_r,
            lite_cfg,
        )
    });
    let base_lite = base_lite_owned.as_ref().unwrap_or(base_ultra);
    let (cur_lite_e, cur_ultra_e) = (base_lite.res_tot_e, base_ultra.res_tot_e);
    let raw_lite_owned = (op_t_out.tgt_subtracted || same_as_ultra).then(|| {
        fit_kautz_and_fir_on_targets(
            &input_l[..n],
            &input_r[..n],
            &target_l[..n],
            &target_r[..n],
            lite_cfg,
        )
    });
    let raw_lite = raw_lite_owned.as_ref().unwrap_or(base_lite);
    let b32_l: Vec<f64> = (0..n).map(|t| target_l[t] - raw_lite.res_l[t]).collect();
    let b32_r: Vec<f64> = (0..n).map(|t| target_r[t] - raw_lite.res_r[t]).collect();

    let (mut ff_quad, mut deconv_l, mut deconv_r) = seed_series_feedforward_reflections(
        [
            &input_l[..n],
            &input_r[..n],
            &b32_l,
            &b32_r,
            &raw_lite.res_l,
            &raw_lite.res_r,
            &target_l[..n],
            &target_r[..n],
        ],
        cfg.start,
        cfg.sample_rate_hz,
    )?;

    let deconv_lite_cfg = KautzFirFitConfig {
        use_varpro: same_as_ultra,
        ..lite_cfg
    };
    let mut cand_lite = fit_kautz_and_fir_on_targets(
        &input_l[..n],
        &input_r[..n],
        &deconv_l,
        &deconv_r,
        deconv_lite_cfg,
    );
    let mut alt_st = AltDeconvState {
        input_l: &input_l[..n],
        input_r: &input_r[..n],
        target_l,
        target_r,
        ff_quad: &mut ff_quad,
        deconv_l: &mut deconv_l,
        deconv_r: &mut deconv_r,
        cand_lite: &mut cand_lite,
    };
    run_alternating_deconv_loop(deconv_lite_cfg, cfg.start, cfg.sample_rate_hz, &mut alt_st);

    let b_lite_new_l: Vec<f64> = (0..n).map(|t| deconv_l[t] - cand_lite.res_l[t]).collect();
    let b_lite_new_r: Vec<f64> = (0..n).map(|t| deconv_r[t] - cand_lite.res_r[t]).collect();
    let lite_new_e = eval_series_ff_quad_residual_energy(
        &b_lite_new_l,
        &b_lite_new_r,
        &target_l[..n],
        &target_r[..n],
        &ff_quad,
        cfg.sample_rate_hz,
        cfg.start,
    );
    let (lite_thresh, ultra_thresh) = if op_t_out.tgt_subtracted {
        (0.50 * cur_lite_e, 0.50 * cur_ultra_e)
    } else {
        (0.80 * cur_lite_e, 0.90 * cur_ultra_e)
    };
    if lite_new_e >= lite_thresh {
        return None;
    }

    let cand_ultra = if same_as_ultra {
        cand_lite
    } else {
        fit_kautz_and_fir_on_targets(
            &input_l[..n],
            &input_r[..n],
            &deconv_l,
            &deconv_r,
            KautzFirFitConfig {
                use_varpro: true,
                ..cfg
            },
        )
    };
    let b_ultra_l: Vec<f64> = (0..n).map(|t| deconv_l[t] - cand_ultra.res_l[t]).collect();
    let b_ultra_r: Vec<f64> = (0..n).map(|t| deconv_r[t] - cand_ultra.res_r[t]).collect();
    let ultra_new_e = if same_as_ultra {
        lite_new_e
    } else {
        eval_series_ff_quad_residual_energy(
            &b_ultra_l,
            &b_ultra_r,
            &target_l[..n],
            &target_r[..n],
            &ff_quad,
            cfg.sample_rate_hz,
            cfg.start,
        )
    };
    if ultra_new_e >= ultra_thresh {
        return None;
    }

    let max_delay = (0..4)
        .filter(|&lane| ff_quad.input_gains[lane] > 0.0)
        .map(|lane| ff_quad.delay_samples[lane])
        .fold(0.0_f64, f64::max);
    Some(AcceptedSeriesReflections {
        kautz: cand_ultra.kautz,
        fir_l: cand_ultra.fir_l,
        fir_r: cand_ultra.fir_r,
        res_tot_e: ultra_new_e,
        ff_quad,
        delay_samp: max_delay,
    })
}
