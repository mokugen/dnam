//! `< 5 ms` `2,048`-bin ERB frequency-domain Sanathanan–Koerner / Vector Fitting post-strip
//! modal & reflection identifier (`Strip 0` coupled `[L_4 -> M_4 -> L_5]` + `[16, 32, 48, 64]`
//! continuous-lag `1x` `T` reflections) paired with `524,288`-pt GCC-PHAT delay seeding and
//! `SSM-LFO` modulation/shimmer seeding (`ADR-0030`, `ref[train.pipeline.physics-probe]`,
//! `ref[dsp.op-m.kautz.coupled-form]`, `ref[dsp.op-m.kautz.pole-extraction]`).

mod deconv;
pub mod erb_grid;
pub mod kautz_map;
mod metrics;
pub mod sk_solver;
pub mod wh_split;

use dnam_vm::bin::STRIP_POST_S3_MODAL_BIQUADS;

use crate::error::TrainError;
use crate::solver::model::{NUM_SPARSE_ER_TAPS_ULTRA, SonaV5ModelF64, SparseErTapF64};
use crate::solver::seeders::{
    SsmLfoSeed, detect_gcc_phat_cepstrum_peaks, scaled_gcc_max_lag, seed_ssm_lfo_and_shimmer,
};

use deconv::{
    PostModalFit, deconvolve_er_per_channel, eval_post_modal_only,
    expand_factored_er_pool_with_cross_terms, extract_er_via_homomorphic_cepstrum,
    fit_post_modal_and_g0, fit_refined_post_modal, identify_unbiased_er_with_aux_cabinet,
    inject_short_lag_er_candidates,
};
pub(crate) use deconv::{prune_and_sort_er_taps, refine_sparse_er_damping_and_gains};
use metrics::{complex_fit_metrics, spectrum_has_signal};

pub use erb_grid::{
    BlaStimulusFraming, ERB_VF_MAX_HZ, ERB_VF_MIN_HZ, ErbSpectrum2048, NUM_ERB_VF_BINS,
    T_REFL_VF_MAX_DELAY_48K, build_erb_frequency_grid, estimate_erb_bla_spectrum,
    estimate_erb_bla_spectrum_with_framing, eval_sparse_er_at_freqs, extract_sparse_er_candidates,
    hz_to_erb,
};
pub use kautz_map::{
    CoupledModalBiquadF64, eval_coupled_modal_at_freqs, project_coupled_modal_into_strip_l45,
};
pub(crate) use kautz_map::{
    DualModeMasterTarget, SparseErErbCtx, solve_coupled_modal_and_g0_dual_erb,
    solve_sparse_er_gains_erb,
};
pub use sk_solver::{RelocatedModalPole, real_matrix_eigenvalues, relocate_poles_vector_fitting};
pub use wh_split::{
    WienerHammersteinSplitInput, WienerHammersteinSplitResult,
    factorize_wiener_hammerstein_spectra, seed_strip_l0_from_pre_spectrum,
    seed_strip_two_stage_pre_cascade,
};

/// Configuration for `< 5 ms` `2,048`-bin ERB post-strip modal + `1x` `T` reflection Vector Fitting.
#[derive(Clone, Debug)]
pub struct ErbVectorFitConfig {
    /// Number of ERB frequency bins (`NUM_ERB_VF_BINS = 2,048` canonical).
    pub num_erb_bins: usize,
    /// Number of coupled `[L_4 -> M_4 -> L_5]` modal biquads to fit (`0..=8`).
    pub num_modal_biquads: usize,
    /// Maximum number of cascaded `1x` `T` reflection taps (`[16, 32, 48, 64]`).
    pub max_t_reflections: usize,
    /// Core oversampling multiplier (`1` or `2`) for `[L_4 -> M_4 -> L_5]` bilinear prewarping.
    pub core_oversample_factor: usize,
    /// Number of Gustavsen–Semlyen pole relocation iterations (`3` canonical).
    pub vf_iters: usize,
    /// Relative Cholesky ridge regularization for `[L_4 -> M_4 -> L_5]` / `T_refl`.
    pub ridge_rel: f64,
    /// Minimum reflection lag in host samples for `1x` `T` reflection detection (`24` default).
    pub er_min_lag_samples: usize,
    /// Core oversampler group delay `D_os` subtracted from GCC-PHAT `Op-T` crossbar lags (`20` Live 2x).
    pub core_os_delay_samples: f64,
    /// Optional explicit stimulus framing (`period_fft_len`, `sample_range`, `excited_bins`).
    pub bla_framing: Option<BlaStimulusFraming>,
}

impl Default for ErbVectorFitConfig {
    fn default() -> Self {
        Self {
            num_erb_bins: NUM_ERB_VF_BINS,
            num_modal_biquads: STRIP_POST_S3_MODAL_BIQUADS,
            max_t_reflections: NUM_SPARSE_ER_TAPS_ULTRA,
            core_oversample_factor: 1,
            vf_iters: 3,
            ridge_rel: 1.0e-8,
            er_min_lag_samples: 8,
            core_os_delay_samples: crate::solver::eval::CORE_PDC_LIVE_2X as f64,
            bla_framing: None,
        }
    }
}

/// Fitted Strip-Highway `Strip 0` `[L_4 -> M_4 -> L_5]` modal cascade + `[16..64]` `1x` `T`
/// reflections and paired temporal seeds.
#[derive(Clone, Debug)]
pub struct ErbVectorFitResult {
    /// Direct feedthrough scalar gain `[L, R]` projected into `Strip 0` `HP_5` / `L_4..L_5` readout.
    pub g0_lr: [f64; 2],
    /// `true` when `spec` had active signal energy and fitted finite modal/reflection weights.
    pub modal_valid: bool,
    /// Fitted coupled `[L_4 -> M_4 -> L_5]` modal biquads (`<= 8`: `0..4` on `L_4`, `4..8` on `L_5`).
    pub modal_biquads: Vec<CoupledModalBiquadF64>,
    /// Fitted `[16, 32, 48, 64]` continuous-lag `1x` `T` reflections.
    pub t_reflections: Box<[SparseErTapF64; NUM_SPARSE_ER_TAPS_ULTRA]>,
    /// Active count of fitted `1x` `T` reflection taps.
    pub active_er_count: usize,
    /// Full cepstrally detected `1x` `T` reflection candidate pool (up to `64`) for incremental tiers.
    pub er_pool: Vec<SparseErTapF64>,
    /// Optional `SSM-LFO` modulation & shimmer seed extracted when raw audio is supplied.
    pub ssm_lfo_seed: Option<SsmLfoSeed>,
    /// Optional GCC-PHAT `Op-T` crossbar lag seeds (`48 kHz` samples, `>= 42.0`).
    pub op_t_delay_seeds_48k: Vec<f64>,
    /// Complex relative ERB fit error in dB (`10 * log10(||H_hat - H||^2 / ||H||^2)`).
    pub complex_fit_err_db: f64,
    /// Max absolute `36`-ERB band-averaged LTAS magnitude error in dB.
    pub ltas_max_err_db: f64,
    /// Max absolute single-bin ERB magnitude mismatch in dB across active bins.
    pub max_mag_err_db: f64,
}

/// Evaluates the Strip-Highway post-`S_3` modal + `1x` `T` reflection cascade
/// $H_{\text{ac},c}(e^{j\omega}) = (g_{0,c} + H_{\text{modal},c}(e^{j\omega_{\text{core}}}))(1 + T_{\text{refl},c}(e^{j\omega}))$
/// across `freqs_hz`.
#[must_use]
pub fn eval_post_modal_and_refl_at_bins(
    g0_lr: [f64; 2],
    modal_biquads: &[CoupledModalBiquadF64],
    t_reflections: &[SparseErTapF64],
    freqs_hz: &[f64],
    sample_rate_hz: f64,
    core_sr_hz: f64,
) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let n = freqs_hz.len();
    let (lm_l, lm_r) = eval_coupled_modal_at_freqs(modal_biquads, freqs_hz, core_sr_hz);
    let (er_l, er_r) = eval_sparse_er_at_freqs(t_reflections, freqs_hz, sample_rate_hz);
    let mut out_l = vec![[0.0_f64; 2]; n];
    let mut out_r = vec![[0.0_f64; 2]; n];
    for i in 0..n {
        let cab_lr = g0_lr[0] + lm_l[i][0];
        let cab_li = lm_l[i][1];
        let p_lr = 1.0 + er_l[i][0];
        let p_li = er_l[i][1];
        out_l[i] = [cab_lr * p_lr - cab_li * p_li, cab_lr * p_li + cab_li * p_lr];

        let cab_rr = g0_lr[1] + lm_r[i][0];
        let cab_ri = lm_r[i][1];
        let p_rr = 1.0 + er_r[i][0];
        let p_ri = er_r[i][1];
        out_r[i] = [cab_rr * p_rr - cab_ri * p_ri, cab_rr * p_ri + cab_ri * p_rr];
    }
    (out_l, out_r)
}

/// Runs `< 5 ms` `2,048`-bin ERB frequency-domain Sanathanan–Koerner / Vector Fitting to identify
/// `Strip 0` coupled `[L_4 -> M_4 -> L_5]` (`<= 8` modal biquads + `g_0`) and `[16..64]` `1x` `T`
/// continuous-lag reflections from an empirical [`ErbSpectrum2048`].
pub fn fit_acoustic_erb_vector_fit(
    spec: &ErbSpectrum2048,
    cfg: &ErbVectorFitConfig,
) -> Result<ErbVectorFitResult, TrainError> {
    fit_acoustic_erb_vector_fit_with_audio(spec, None, None, cfg)
}

pub(crate) fn fit_acoustic_erb_vector_fit_with_audio(
    spec: &ErbSpectrum2048,
    dry_l: Option<&[f64]>,
    target_l: Option<&[f64]>,
    cfg: &ErbVectorFitConfig,
) -> Result<ErbVectorFitResult, TrainError> {
    let n = spec
        .freqs_hz
        .len()
        .min(spec.h_l.len())
        .min(spec.h_r.len())
        .min(spec.weights.len());
    if n < 16 {
        return Err(TrainError::InvalidDimensions {
            context: "fit_acoustic_erb_vector_fit",
            expected: 16,
            actual: n,
        });
    }
    let sr = spec.sample_rate_hz.clamp(8_000.0, 384_000.0);
    let core_os = cfg.core_oversample_factor.clamp(1, 4);
    let core_sr = sr * (core_os as f64);
    let n_modal = cfg.num_modal_biquads.min(STRIP_POST_S3_MODAL_BIQUADS);
    let max_er = cfg.max_t_reflections.min(NUM_SPARSE_ER_TAPS_ULTRA);
    let freqs = &spec.freqs_hz[..n];
    let h_l = &spec.h_l[..n];
    let h_r = &spec.h_r[..n];
    let weights = &spec.weights[..n];

    if !spectrum_has_signal(h_l, h_r, weights) {
        return Ok(ErbVectorFitResult {
            g0_lr: [0.0, 0.0],
            modal_valid: false,
            modal_biquads: Vec::new(),
            t_reflections: Box::new([SparseErTapF64::default(); NUM_SPARSE_ER_TAPS_ULTRA]),
            active_er_count: 0,
            er_pool: Vec::new(),
            ssm_lfo_seed: None,
            op_t_delay_seeds_48k: Vec::new(),
            complex_fit_err_db: 0.0,
            ltas_max_err_db: 0.0,
            max_mag_err_db: 0.0,
        });
    }

    let detect_er = max_er > 0 && !spec.ir_l.is_empty() && !spec.ir_r.is_empty();
    let er_min_lag = cfg.er_min_lag_samples.max(4);
    let er_taps: Vec<SparseErTapF64> = if detect_er {
        extract_er_via_homomorphic_cepstrum(
            &spec.ir_l,
            &spec.ir_r,
            dry_l,
            target_l,
            sr,
            er_min_lag,
            NUM_SPARSE_ER_TAPS_ULTRA,
        )
    } else {
        Vec::new()
    };

    let (cab_fit, mut er_taps, best_8bq_err) = if max_er > 0 && (!er_taps.is_empty() || detect_er) {
        let mut cur_er = er_taps;
        let dec0 = deconvolve_er_per_channel(h_l, h_r, &cur_er, freqs, weights, sr);
        let w_p0: Vec<f64> = dec0
            .w_l
            .iter()
            .zip(&dec0.w_r)
            .map(|(&wl, &wr)| 0.5 * (wl + wr))
            .collect();
        let poles0 = if n_modal > 0 {
            sk_solver::relocate_poles_vector_fitting_stereo(
                freqs,
                &dec0.h_l,
                &dec0.h_r,
                &dec0.w_l,
                &dec0.w_r,
                core_sr,
                n_modal,
                cfg.vf_iters,
            )
        } else {
            Vec::new()
        };
        let mut cur_cab = fit_post_modal_and_g0(
            &poles0,
            freqs,
            &dec0.h_l,
            &dec0.h_r,
            &w_p0,
            core_sr,
            cfg.ridge_rel,
        )?;
        let (hc_0_l, hc_0_r) =
            eval_post_modal_only(cur_cab.g0_lr, &cur_cab.biquads, freqs, core_sr);
        inject_short_lag_er_candidates(
            &mut cur_er,
            &poles0,
            &cur_cab,
            &hc_0_l,
            &hc_0_r,
            &kautz_map::SparseErErbCtx {
                freqs_hz: freqs,
                h_cab_l: &hc_0_l,
                h_cab_r: &hc_0_r,
                h_bla_l: h_l,
                h_bla_r: h_r,
                weights,
                sample_rate_hz: sr,
                ridge_rel: cfg.ridge_rel,
            },
            core_sr,
            max_er,
        );
        let init_stereo = kautz_map::solve_joint_modal_and_er_gains_dual_erb(
            &poles0,
            cur_cab.g0_lr,
            &cur_cab.biquads,
            freqs,
            &hc_0_l,
            &hc_0_r,
            h_l,
            h_r,
            &mut cur_er,
            weights,
            sr,
            core_sr,
            cfg.ridge_rel,
        )?;
        cur_cab = PostModalFit {
            g0_lr: init_stereo.g0_lr,
            biquads: init_stereo.biquads,
        };
        let (hc_er_l, hc_er_r) =
            eval_post_modal_only(cur_cab.g0_lr, &cur_cab.biquads, freqs, core_sr);
        refine_sparse_er_damping_and_gains(
            &mut cur_er,
            &kautz_map::SparseErErbCtx {
                freqs_hz: freqs,
                h_cab_l: &hc_er_l,
                h_cab_r: &hc_er_r,
                h_bla_l: h_l,
                h_bla_r: h_r,
                weights,
                sample_rate_hz: sr,
                ridge_rel: cfg.ridge_rel,
            },
        )?;
        prune_and_sort_er_taps(&mut cur_er);

        let dec1 = deconvolve_er_per_channel(h_l, h_r, &cur_er, freqs, weights, sr);
        let w_p1: Vec<f64> = dec1
            .w_l
            .iter()
            .zip(&dec1.w_r)
            .map(|(&wl, &wr)| 0.5 * (wl + wr))
            .collect();
        let mut poles_cur = if n_modal > 0 {
            sk_solver::relocate_poles_vector_fitting_stereo(
                freqs,
                &dec1.h_l,
                &dec1.h_r,
                &dec1.w_l,
                &dec1.w_r,
                core_sr,
                n_modal,
                cfg.vf_iters,
            )
        } else {
            Vec::new()
        };
        cur_cab = fit_post_modal_and_g0(
            &poles_cur,
            freqs,
            &dec1.h_l,
            &dec1.h_r,
            &w_p1,
            core_sr,
            cfg.ridge_rel,
        )?;
        poles_cur = cur_cab
            .biquads
            .iter()
            .map(|b| {
                let fc = 2.0_f64.powf(b.log2_fc_hz).clamp(15.0, 0.47 * core_sr);
                RelocatedModalPole {
                    g: (core::f64::consts::PI * fc / core_sr).tan(),
                    log2_fc_hz: b.log2_fc_hz,
                    k: b.k,
                }
            })
            .collect();

        let mut best_cab = cur_cab.clone();
        let mut best_er = cur_er.clone();
        let mut best_err = complex_fit_metrics(
            best_cab.g0_lr,
            &best_cab.biquads,
            &best_er,
            freqs,
            h_l,
            h_r,
            weights,
            sr,
            core_sr,
        )
        .0;

        for _sweep in 0..6 {
            let (hc_cur_l, hc_cur_r) =
                eval_post_modal_only(cur_cab.g0_lr, &cur_cab.biquads, freqs, core_sr);
            let joint = kautz_map::solve_joint_modal_and_er_gains_dual_erb(
                &poles_cur,
                cur_cab.g0_lr,
                &cur_cab.biquads,
                freqs,
                &hc_cur_l,
                &hc_cur_r,
                h_l,
                h_r,
                &mut cur_er,
                weights,
                sr,
                core_sr,
                cfg.ridge_rel,
            )?;
            cur_cab.g0_lr = joint.g0_lr;
            cur_cab.biquads = joint.biquads;
            prune_and_sort_er_taps(&mut cur_er);

            if !cur_cab.biquads.is_empty() {
                let (er_l, er_r) = eval_sparse_er_at_freqs(&cur_er, freqs, sr);
                kautz_map::refine_coupled_modal_poles_gn(
                    &mut cur_cab.biquads,
                    &kautz_map::ModalPoleGnCtx {
                        freqs_hz: freqs,
                        g0_lr: cur_cab.g0_lr,
                        er_l: &er_l,
                        er_r: &er_r,
                        h_bla_l: h_l,
                        h_bla_r: h_r,
                        weights,
                        core_sr_hz: core_sr,
                        num_iters: 4,
                    },
                )?;
                poles_cur = cur_cab
                    .biquads
                    .iter()
                    .map(|b| {
                        let fc = 2.0_f64.powf(b.log2_fc_hz).clamp(15.0, 0.47 * core_sr);
                        RelocatedModalPole {
                            g: (core::f64::consts::PI * fc / core_sr).tan(),
                            log2_fc_hz: b.log2_fc_hz,
                            k: b.k,
                        }
                    })
                    .collect();
            }

            let (hc_after_l, hc_after_r) =
                eval_post_modal_only(cur_cab.g0_lr, &cur_cab.biquads, freqs, core_sr);
            refine_sparse_er_damping_and_gains(
                &mut cur_er,
                &kautz_map::SparseErErbCtx {
                    freqs_hz: freqs,
                    h_cab_l: &hc_after_l,
                    h_cab_r: &hc_after_r,
                    h_bla_l: h_l,
                    h_bla_r: h_r,
                    weights,
                    sample_rate_hz: sr,
                    ridge_rel: cfg.ridge_rel,
                },
            )?;
            let joint_lock = kautz_map::solve_joint_modal_and_er_gains_dual_erb(
                &poles_cur,
                cur_cab.g0_lr,
                &cur_cab.biquads,
                freqs,
                &hc_after_l,
                &hc_after_r,
                h_l,
                h_r,
                &mut cur_er,
                weights,
                sr,
                core_sr,
                cfg.ridge_rel,
            )?;
            cur_cab.g0_lr = joint_lock.g0_lr;
            cur_cab.biquads = joint_lock.biquads;

            let err_cur = complex_fit_metrics(
                cur_cab.g0_lr,
                &cur_cab.biquads,
                &cur_er,
                freqs,
                h_l,
                h_r,
                weights,
                sr,
                core_sr,
            )
            .0;
            if err_cur <= best_err {
                best_err = err_cur;
                best_cab = cur_cab.clone();
                best_er = cur_er.clone();
            }
            if best_err <= -65.0 {
                break;
            }
        }
        (best_cab, best_er, best_err)
    } else {
        let cab_pure = fit_refined_post_modal(
            freqs,
            h_l,
            h_r,
            weights,
            core_sr,
            n_modal,
            cfg.vf_iters,
            cfg.ridge_rel,
        )?;
        (cab_pure, Vec::new(), 0.0)
    };

    let mut cab_fit = cab_fit;
    let mut used_aux_er = false;
    if max_er > 0
        && !er_taps.is_empty()
        && best_8bq_err > -58.0
        && let Ok((aux_er, aux_err_db)) = identify_unbiased_er_with_aux_cabinet(
            &er_taps,
            freqs,
            h_l,
            h_r,
            weights,
            sr,
            core_sr,
            cfg.vf_iters,
            cfg.ridge_rel,
        )
        && !aux_er.is_empty()
        && aux_err_db + 2.0 < best_8bq_err
    {
        er_taps = aux_er;
        used_aux_er = true;
    }

    prune_and_sort_er_taps(&mut er_taps);
    let base_er_len = er_taps.len();
    let er_pool = expand_factored_er_pool_with_cross_terms(&er_taps, sr, NUM_SPARSE_ER_TAPS_ULTRA);
    er_taps = er_pool[..er_pool.len().min(max_er)].to_vec();
    if n_modal > 0 && (used_aux_er || er_taps.len() > base_er_len) {
        let dec_f = deconvolve_er_per_channel(h_l, h_r, &er_taps, freqs, weights, sr);
        let w_f: Vec<f64> = dec_f
            .w_l
            .iter()
            .zip(&dec_f.w_r)
            .map(|(&wl, &wr)| 0.5 * (wl + wr))
            .collect();
        cab_fit = fit_refined_post_modal(
            freqs,
            &dec_f.h_l,
            &dec_f.h_r,
            &w_f,
            core_sr,
            n_modal,
            cfg.vf_iters.max(4),
            cfg.ridge_rel,
        )?;
    }

    let (complex_fit_err_db, ltas_max_err_db, max_mag_err_db) = complex_fit_metrics(
        cab_fit.g0_lr,
        &cab_fit.biquads,
        &er_taps,
        freqs,
        h_l,
        h_r,
        weights,
        sr,
        core_sr,
    );

    let mut t_reflections = Box::new([SparseErTapF64::default(); NUM_SPARSE_ER_TAPS_ULTRA]);
    let active_er_count = er_taps.len().min(NUM_SPARSE_ER_TAPS_ULTRA);
    for i in 0..active_er_count {
        t_reflections[i] = er_taps[i];
    }

    Ok(ErbVectorFitResult {
        g0_lr: cab_fit.g0_lr,
        modal_valid: true,
        modal_biquads: cab_fit.biquads,
        t_reflections,
        active_er_count,
        er_pool,
        ssm_lfo_seed: None,
        op_t_delay_seeds_48k: Vec::new(),
        complex_fit_err_db,
        ltas_max_err_db,
        max_mag_err_db,
    })
}

/// Executes Pass-1 post-strip `[L_4 -> M_4 -> L_5]` + `[16..64]` `1x` `T` reflection seeding on
/// aligned stereo audio, applying fitted modal biquads onto `model.strips[0]` and reflection taps
/// onto `model.t_reflections` plus GCC-PHAT delay seeds and `SSM-LFO` modulation seeds.
pub fn seed_v5_acoustic_and_temporal_from_audio(
    model: &mut SonaV5ModelF64,
    dry_l: &[f64],
    dry_r: &[f64],
    target_l: &[f64],
    target_r: &[f64],
    cfg: &ErbVectorFitConfig,
) -> Result<ErbVectorFitResult, TrainError> {
    let sr = model.sample_rate_hz;
    let avail = dry_l
        .len()
        .min(dry_r.len())
        .min(target_l.len())
        .min(target_r.len());
    let pdc = if cfg.core_os_delay_samples.is_finite() && cfg.core_os_delay_samples > 0.0 {
        cfg.core_os_delay_samples.round() as usize
    } else {
        0
    };
    let (dl_ac, dr_ac, tl_ac, tr_ac) = if pdc > 0 && avail > pdc + 256 {
        (
            &dry_l[..avail - pdc],
            &dry_r[..avail - pdc],
            &target_l[pdc..avail],
            &target_r[pdc..avail],
        )
    } else {
        (
            &dry_l[..avail],
            &dry_r[..avail],
            &target_l[..avail],
            &target_r[..avail],
        )
    };
    let spec = estimate_erb_bla_spectrum_with_framing(
        dl_ac,
        dr_ac,
        tl_ac,
        tr_ac,
        sr,
        cfg.num_erb_bins,
        cfg.bla_framing.as_ref(),
    )?;
    let mut cfg_eff = cfg.clone();
    if cfg_eff.core_oversample_factor <= 1 && model.oversample_factor >= 2 && sr <= 192_000.0 {
        cfg_eff.core_oversample_factor = 2;
    }
    let mut fit =
        fit_acoustic_erb_vector_fit_with_audio(&spec, Some(dl_ac), Some(tl_ac), &cfg_eff)?;
    let max_lag = scaled_gcc_max_lag(avail, sr);
    let gcc = detect_gcc_phat_cepstrum_peaks(dry_l, dry_r, target_l, target_r, 0, max_lag);
    let scale_48k = 48_000.0 / sr.max(8_000.0);
    let mut op_t_delays = Vec::new();
    for &(lag_samp, snr) in &gcc.peaks {
        let d_eff = lag_samp - cfg.core_os_delay_samples;
        let d_48k = d_eff * scale_48k;
        if (42.0..=240_000.0).contains(&d_48k) && snr >= 3.5 {
            op_t_delays.push(d_48k);
        }
    }
    fit.op_t_delay_seeds_48k = op_t_delays;
    fit.ssm_lfo_seed = Some(seed_ssm_lfo_and_shimmer(dry_l, target_l, sr));

    *model.t_reflections = *fit.t_reflections;
    if fit.modal_valid {
        crate::solver::booster::set_strip_unity_passthrough(&mut model.strips[0]);
        project_coupled_modal_into_strip_l45(&mut model.strips[0], fit.g0_lr, &fit.modal_biquads);
    }
    model.clamp_stability_bounds();

    Ok(fit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::losses::fft::Radix2FftPlan;
    use crate::solver::eval::{SonaV5EvalConfig, eval_v5_model_forward};
    use dnam_vm::Tier;

    #[test]
    fn test_erb_vector_fit_modal_plus_room_er_oracle_clears_50db_and_ltas() {
        // verify[dsp.op-m.kautz.pole-extraction]
        let sr = 48_000.0;
        let modal_specs = [
            (110.0_f64, 0.22_f64, 0.28_f64, -0.18_f64),
            (265.0, 0.16, -0.22, 0.24),
            (640.0, 0.14, 0.19, 0.21),
            (1_380.0, 0.18, -0.25, -0.15),
            (2_950.0, 0.20, 0.17, -0.22),
            (5_800.0, 0.26, -0.14, 0.16),
        ];
        let target_biquads: Vec<CoupledModalBiquadF64> = modal_specs
            .iter()
            .map(|&(fc, k, wlp, wbp)| CoupledModalBiquadF64 {
                log2_fc_hz: fc.log2(),
                k,
                b_gamma: 1.0,
                w_lp_l: wlp,
                w_lp_r: wlp * 0.92,
                w_bp_l: wbp,
                w_bp_r: wbp * 1.05,
            })
            .collect();
        let er_specs = [
            (112.0_f64, 0.24_f64, 0.20_f64, 5_500.0_f64),
            (198.0, -0.18, 0.16, 4_200.0),
            (340.0, 0.14, -0.15, 3_600.0),
            (520.0, -0.11, -0.10, 2_800.0),
            (780.0, 0.08, 0.09, 2_400.0),
            (940.0, -0.06, 0.07, 1_900.0),
        ];
        let mut target_model = SonaV5ModelF64::new(sr);
        target_model.oversample_factor = 1;
        crate::solver::booster::set_strip_unity_passthrough(&mut target_model.strips[0]);
        project_coupled_modal_into_strip_l45(
            &mut target_model.strips[0],
            [1.0, 1.0],
            &target_biquads,
        );
        for (r, &(d, gl, gr, fc)) in er_specs.iter().enumerate() {
            target_model.t_reflections[r] = SparseErTapF64 {
                delay_samples_48k: d,
                gain_l: gl,
                gain_r: gr,
                damp_log2_fc_hz: fc.log2(),
            };
        }

        let freqs = build_erb_frequency_grid(sr, NUM_ERB_VF_BINS);
        // 1. Pure coupled [L_4 -> M_4 -> L_5] modal cabinet (zero ER) clears <= -55 dB.
        let (h_cab_only_l, h_cab_only_r) =
            eval_post_modal_and_refl_at_bins([1.0, 1.0], &target_biquads, &[], &freqs, sr, sr);
        let cab_spec = ErbSpectrum2048 {
            sample_rate_hz: sr,
            freqs_hz: freqs.clone(),
            h_l: h_cab_only_l,
            h_r: h_cab_only_r,
            weights: vec![1.0; NUM_ERB_VF_BINS],
            ir_l: Vec::new(),
            ir_r: Vec::new(),
        };
        let cab_cfg = ErbVectorFitConfig {
            num_modal_biquads: 8,
            max_t_reflections: 0,
            ..ErbVectorFitConfig::default()
        };
        let cab_res = fit_acoustic_erb_vector_fit(&cab_spec, &cab_cfg).unwrap();
        assert!(
            cab_res.complex_fit_err_db <= -55.0,
            "pure coupled [L_4->M_4->L_5] fit expected <= -55 dB, got {:.2} dB (max_mag={:.4} dB)",
            cab_res.complex_fit_err_db,
            cab_res.max_mag_err_db
        );

        // 2. Full coupled [L_4 -> M_4 -> L_5] modal cabinet + damped stereo room T_refl clears <= -50 dB & <= 0.02 dB.
        let (h_l, h_r) = eval_post_modal_and_refl_at_bins(
            [1.0, 1.0],
            &target_biquads,
            target_model.t_reflections.as_slice(),
            &freqs,
            sr,
            sr,
        );
        let n_ir = 4_096_usize;
        let uniform_freqs: Vec<f64> = (0..=n_ir / 2)
            .map(|k| (k as f64) * sr / (n_ir as f64))
            .collect();
        let (uh_l, uh_r) = eval_post_modal_and_refl_at_bins(
            [1.0, 1.0],
            &target_biquads,
            target_model.t_reflections.as_slice(),
            &uniform_freqs,
            sr,
            sr,
        );
        let plan = Radix2FftPlan::new(n_ir).unwrap();
        let mut ir_l_re = vec![0.0_f64; n_ir];
        let mut ir_l_im = vec![0.0_f64; n_ir];
        let mut ir_r_re = vec![0.0_f64; n_ir];
        let mut ir_r_im = vec![0.0_f64; n_ir];
        for k in 0..=n_ir / 2 {
            ir_l_re[k] = uh_l[k][0];
            ir_l_im[k] = uh_l[k][1];
            ir_r_re[k] = uh_r[k][0];
            ir_r_im[k] = uh_r[k][1];
            if k > 0 && k < n_ir / 2 {
                ir_l_re[n_ir - k] = uh_l[k][0];
                ir_l_im[n_ir - k] = -uh_l[k][1];
                ir_r_re[n_ir - k] = uh_r[k][0];
                ir_r_im[n_ir - k] = -uh_r[k][1];
            }
        }
        plan.ifft_in_place(&mut ir_l_re, &mut ir_l_im);
        plan.ifft_in_place(&mut ir_r_re, &mut ir_r_im);

        let spec = ErbSpectrum2048 {
            sample_rate_hz: sr,
            freqs_hz: freqs,
            h_l,
            h_r,
            weights: vec![1.0; NUM_ERB_VF_BINS],
            ir_l: ir_l_re[..2_048].to_vec(),
            ir_r: ir_r_re[..2_048].to_vec(),
        };
        let cfg = ErbVectorFitConfig {
            num_modal_biquads: 8,
            max_t_reflections: 16,
            core_os_delay_samples: crate::solver::eval::CORE_PDC_BYPASS_1X as f64,
            ..ErbVectorFitConfig::default()
        };
        let res = fit_acoustic_erb_vector_fit(&spec, &cfg).unwrap();
        assert!(
            res.complex_fit_err_db <= -50.0,
            "expected <= -50 dB complex fit, got {:.2} dB (ltas={:.4} dB, max_bin={:.4} dB, er_cnt={})",
            res.complex_fit_err_db,
            res.ltas_max_err_db,
            res.max_mag_err_db,
            res.active_er_count,
        );
        assert!(
            res.ltas_max_err_db <= 0.02,
            "expected <= 0.02 dB 36-ERB LTAS err, got {:.4} dB (complex={:.2} dB)",
            res.ltas_max_err_db,
            res.complex_fit_err_db
        );
        assert!(res.active_er_count >= 6);

        // 3. Full audio-entry seeding API on broadband stereo audio.
        let n_sig = 4_096_usize;
        let dry_l: Vec<f64> = (0..n_sig)
            .map(|i| {
                let t = i as f64;
                0.25 * (t * 0.13).sin() + 0.2 * (t * 0.41).cos() + 0.15 * (t * 1.17).sin()
            })
            .collect();
        let dry_r: Vec<f64> = (0..n_sig)
            .map(|i| {
                let t = i as f64;
                0.22 * (t * 0.17).cos() - 0.18 * (t * 0.53).sin() + 0.14 * (t * 1.31).cos()
            })
            .collect();
        let mut seeded = SonaV5ModelF64::new(sr);
        seeded.oversample_factor = 1;
        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Ultra,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        let fwd_ref = eval_v5_model_forward(&target_model, &dry_l, &dry_r, &eval_cfg).unwrap();
        let audio_res = seed_v5_acoustic_and_temporal_from_audio(
            &mut seeded,
            &dry_l,
            &dry_r,
            &fwd_ref.out_l,
            &fwd_ref.out_r,
            &cfg,
        )
        .unwrap();
        assert!(audio_res.ssm_lfo_seed.is_some());
    }

    #[test]
    fn test_erb_vector_fit_recovers_short_1_to_3_sample_stereo_itd_with_crowded_cepstrum() {
        let sr = 48_000.0;
        let freqs = build_erb_frequency_grid(sr, NUM_ERB_VF_BINS);
        let true_er = [
            SparseErTapF64 {
                delay_samples_48k: 1.0,
                gain_l: 0.0,
                gain_r: 0.34,
                damp_log2_fc_hz: 0.0,
            },
            SparseErTapF64 {
                delay_samples_48k: 2.0,
                gain_l: -0.26,
                gain_r: 0.0,
                damp_log2_fc_hz: 0.0,
            },
            SparseErTapF64 {
                delay_samples_48k: 3.0,
                gain_l: 0.0,
                gain_r: -0.19,
                damp_log2_fc_hz: 0.0,
            },
        ];
        let (h_l, h_r) =
            eval_post_modal_and_refl_at_bins([1.0, 1.0], &[], &true_er, &freqs, sr, sr);
        let mut ir_l = vec![0.0_f64; 2_048];
        let mut ir_r = vec![0.0_f64; 2_048];
        ir_l[0] = 1.0;
        ir_r[0] = 1.0;
        ir_r[1] = 0.34;
        ir_l[2] = -0.26;
        ir_r[3] = -0.19;
        for k in 0..20 {
            let lag = 32 + k * 48;
            ir_l[lag] = 8.0e-4;
            ir_r[lag + 4] = -8.0e-4;
        }
        let spec = ErbSpectrum2048 {
            sample_rate_hz: sr,
            freqs_hz: freqs,
            h_l,
            h_r,
            weights: vec![1.0; NUM_ERB_VF_BINS],
            ir_l,
            ir_r,
        };
        let cfg = ErbVectorFitConfig {
            num_modal_biquads: 4,
            max_t_reflections: 16,
            ..ErbVectorFitConfig::default()
        };
        let res = fit_acoustic_erb_vector_fit(&spec, &cfg).unwrap();
        assert!(
            res.complex_fit_err_db <= -55.0,
            "short stereo ITD taps must survive crowded late ripples: got {:.2} dB",
            res.complex_fit_err_db
        );
    }
}
