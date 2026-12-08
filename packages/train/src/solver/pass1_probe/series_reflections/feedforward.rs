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
    let base_lite_matches_ultra = same_as_ultra && cfg.use_varpro;
    let lite_cfg = KautzFirFitConfig {
        fir_n: lite_fir_n,
        k_cap: lite_k_cap,
        use_varpro: true,
        ..cfg
    };
    let base_lite_owned = (!base_lite_matches_ultra).then(|| {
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
    let raw_lite_owned = op_t_out.tgt_subtracted.then(|| {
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
        use_varpro: true,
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

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use super::super::super::op_t_seed::OpTSeedOutcome;
    use super::*;

    fn step_svf_lp_cascade(mut x: f64, g: f64, two_r: &[f64], st: &mut [[f64; 2]]) -> f64 {
        for (s, &tr) in st.iter_mut().zip(two_r) {
            let a1 = 1.0 / (1.0 + g * (g + tr));
            let a2 = g * a1;
            let a3 = g * a2;
            let v3 = x - s[1];
            let v1 = a1 * s[0] + a2 * v3;
            let v2 = s[1] + a2 * s[0] + a3 * v3;
            s[0] = 2.0 * v1 - s[0];
            s[1] = 2.0 * v2 - s[1];
            x = v2;
        }
        x
    }

    fn synth_6pole_4x_os_stereo_reflections(n: usize, sr: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut x = vec![0.0_f64; n];
        let mut rng = 0x517C_C1B7_2722_0A95_u64;
        for (t, dst) in x.iter_mut().enumerate() {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let white = ((rng >> 33) as f64) / ((1_u64 << 30) as f64) - 1.0;
            let sec = (t as f64) / sr;
            let tone = 0.25 * (2.0 * PI * 95.0 * sec).sin()
                + 0.20 * (2.0 * PI * 680.0 * sec + 0.4).cos()
                + 0.15 * (2.0 * PI * 2_900.0 * sec + 1.1).sin();
            *dst = 0.35 * white + 0.35 * tone;
        }

        const RADII_192: [f64; 6] = [0.9985, 0.9940, 0.9890, 0.9850, 0.9810, 0.9760];
        const FREQS_HZ: [f64; 6] = [55.0, 140.0, 1250.0, 2150.0, 3300.0, 4450.0];
        const W_L: [f64; 6] = [0.35, 0.20, 0.28, -0.18, 0.22, -0.15];
        const W_R: [f64; 6] = [0.35, 0.18, -0.22, 0.25, -0.19, 0.17];
        const RING_LEN: usize = 4_096;
        const RING_MASK: usize = RING_LEN - 1;

        let fs_4x = 4.0 * sr;
        let g = (PI * 0.475 / 4.0).tan();
        let two_r4 = [2.0 * (PI / 8.0).sin(), 2.0 * (3.0 * PI / 8.0).sin()];
        let two_r8 = [
            2.0 * (PI / 16.0).sin(),
            2.0 * (3.0 * PI / 16.0).sin(),
            2.0 * (5.0 * PI / 16.0).sin(),
            2.0 * (7.0 * PI / 16.0).sin(),
        ];
        let poles: [(f64, f64, f64); 6] = core::array::from_fn(|m| {
            let omega = 2.0 * PI * FREQS_HZ[m] / fs_4x;
            let (s, c) = omega.sin_cos();
            (RADII_192[m], s, c)
        });

        let mut prev_in = 0.0_f64;
        let mut up_st = [[0.0_f64; 2]; 2];
        let mut down_l = [[0.0_f64; 2]; 4];
        let mut down_r = [[0.0_f64; 2]; 4];
        let mut modal_re = [0.0_f64; 6];
        let mut modal_im = [0.0_f64; 6];
        let mut ring_l = vec![0.0_f64; RING_LEN];
        let mut ring_r = vec![0.0_f64; RING_LEN];
        let mut wr_idx = 0_usize;

        let mut y_l = vec![0.0_f64; n];
        let mut y_r = vec![0.0_f64; n];
        for (t, &xv) in x.iter().enumerate() {
            let x_comp = 1.185 * xv - 0.185 * prev_in;
            prev_in = xv;
            let (mut out_l, mut out_r) = (0.0_f64, 0.0_f64);
            for sub in 0..4 {
                let u = step_svf_lp_cascade(x_comp, g, &two_r4, &mut up_st);
                let mut acc_l = 0.20 * u;
                let mut acc_r = 0.20 * u;
                for m in 0..6 {
                    let (r, s, c) = poles[m];
                    let nr = r * (c * modal_re[m] - s * modal_im[m]) + u;
                    let ni = r * (s * modal_re[m] + c * modal_im[m]);
                    modal_re[m] = nr;
                    modal_im[m] = ni;
                    let norm_nr = (1.0 - r) * nr;
                    acc_l += W_L[m] * norm_nr;
                    acc_r += W_R[m] * norm_nr;
                }
                let early_l = ring_l[wr_idx.wrapping_sub(356) & RING_MASK] * 0.24
                    - ring_l[wr_idx.wrapping_sub(932) & RING_MASK] * 0.14;
                let early_r = ring_r[wr_idx.wrapping_sub(576) & RING_MASK] * 0.24
                    + ring_r[wr_idx.wrapping_sub(1508) & RING_MASK] * 0.14;
                ring_l[wr_idx] = acc_l;
                ring_r[wr_idx] = acc_r;
                wr_idx = (wr_idx + 1) & RING_MASK;
                let dl = step_svf_lp_cascade(acc_l + early_l, g, &two_r8, &mut down_l);
                let dr = step_svf_lp_cascade(acc_r + early_r, g, &two_r8, &mut down_r);
                if sub == 3 {
                    out_l = dl;
                    out_r = dr;
                }
            }
            y_l[t] = out_l;
            y_r[t] = out_r;
        }
        (x, y_l, y_r)
    }

    #[test]
    fn test_try_accept_series_ff_reflections_6pole_4x_os_ultra_config() {
        let sr = 48_000.0_f64;
        let n = 16_384_usize;
        let start = 512_usize;
        let (x, y_l, y_r) = synth_6pole_4x_os_stereo_reflections(n, sr);
        let tgt_tot_e: f64 = (start..n)
            .map(|t| y_l[t] * y_l[t] + y_r[t] * y_r[t])
            .sum::<f64>()
            .max(1.0e-12);
        let cfg = KautzFirFitConfig {
            sample_rate_hz: sr,
            fir_n: 128,
            k_cap: 32,
            start,
            tgt_tot_e,
            r_max_phys: 0.9992,
            use_varpro: true,
        };
        let base_ultra = fit_kautz_and_fir_on_targets(&x, &x, &y_l, &y_r, cfg);
        let op_t_out = OpTSeedOutcome {
            dominant_delay_samples: 0.0,
            estimated_loop_gain: 0.0,
            incoherent_echo_only_soft_seed: false,
            mod_detected: false,
            tgt_subtracted: false,
            tgt_no_opt_l: y_l.clone(),
            tgt_no_opt_r: y_r.clone(),
        };

        let acc = try_accept_series_ff_reflections(&x, &x, &y_l, &y_r, &op_t_out, &base_ultra, cfg)
            .expect("6-pole 4x-OS [89, 144, 233, 377] reflections must accept cleanly");
        assert_eq!(acc.ff_quad.g_loop, 0.0);
        let dl = [acc.ff_quad.delay_samples[0], acc.ff_quad.delay_samples[2]];
        let dr = [acc.ff_quad.delay_samples[1], acc.ff_quad.delay_samples[3]];
        assert!(dl.iter().any(|&d| (d - 89.0).abs() <= 1.0), "dl={dl:?}");
        assert!(dl.iter().any(|&d| (d - 233.0).abs() <= 1.0), "dl={dl:?}");
        assert!(dr.iter().any(|&d| (d - 144.0).abs() <= 1.0), "dr={dr:?}");
        assert!(dr.iter().any(|&d| (d - 377.0).abs() <= 1.0), "dr={dr:?}");
        assert!(
            acc.res_tot_e < 0.01 * base_ultra.res_tot_e,
            "res_tot_e={} vs base_ultra={}",
            acc.res_tot_e,
            base_ultra.res_tot_e
        );
    }
}
