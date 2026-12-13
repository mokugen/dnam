//! `< 5 ms` `2,048`-bin ERB frequency-domain Sanathanan–Koerner / Vector Fitting acoustic
//! identifier (`[T_dense, L_modal, T_sparse_ER]`) paired with `524,288`-pt GCC-PHAT delay
//! seeding and `SSM-LFO` modulation/shimmer seeding (`ADR-0030`,
//! `ref[train.pipeline.physics-probe]`, `ref[dsp.op-m.kautz.pole-extraction]`).

mod deconv;
pub mod erb_grid;
pub mod kautz_map;
mod metrics;
pub mod sk_solver;

use crate::error::TrainError;
use crate::solver::model::{
    LModalBiquadF64, NUM_L_MODAL_BIQUADS_ULTRA, NUM_SPARSE_ER_TAPS_ULTRA, NUM_T_DENSE_TAPS_ULTRA,
    SonaV5ModelF64, SparseErTapF64,
};
use crate::solver::seeders::{
    SsmLfoSeed, detect_gcc_phat_cepstrum_peaks, scaled_gcc_max_lag, seed_ssm_lfo_and_shimmer,
};

use deconv::{
    deconvolve_er_per_channel, eval_cab_only, extract_er_via_homomorphic_cepstrum,
    fit_refined_cabinet,
};
pub(crate) use deconv::{prune_and_sort_er_taps, refine_sparse_er_damping_and_gains};
use metrics::{complex_fit_metrics, complex_fit_metrics_raw, normalize_cab_with_g0};

pub use erb_grid::{
    BlaStimulusFraming, ERB_VF_MAX_HZ, ERB_VF_MIN_HZ, ErbSpectrum2048, NUM_ERB_VF_BINS,
    build_erb_frequency_grid, estimate_erb_bla_spectrum, estimate_erb_bla_spectrum_with_framing,
    eval_sparse_er_at_freqs, extract_sparse_er_candidates, hz_to_erb,
};
pub use kautz_map::{eval_l_modal_at_freqs, eval_t_dense_at_freqs};
pub use sk_solver::{RelocatedModalPole, real_matrix_eigenvalues, relocate_poles_vector_fitting};

/// Configuration for `< 5 ms` `2,048`-bin ERB acoustic Vector Fitting.
#[derive(Clone, Debug)]
pub struct ErbVectorFitConfig {
    /// Number of ERB frequency bins (`NUM_ERB_VF_BINS = 2,048` canonical).
    pub num_erb_bins: usize,
    /// Number of AP-chained `L_modal` biquads to fit (`8..=32`).
    pub num_l_modal: usize,
    /// Number of monic `T_dense` early FIR taps to fit (`0..=128`).
    pub num_t_dense: usize,
    /// Maximum number of cascaded `T_sparse_ER` early-reflection taps (`0..=32`).
    pub max_sparse_er: usize,
    /// Number of Gustavsen–Semlyen pole relocation iterations (`3` canonical).
    pub vf_iters: usize,
    /// Relative Cholesky ridge regularization for `L_modal` / `T_dense` / `T_sparse_ER`.
    pub ridge_rel: f64,
    /// Minimum reflection lag in host samples for `T_sparse_ER` detection (`48` default).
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
            num_l_modal: NUM_L_MODAL_BIQUADS_ULTRA,
            num_t_dense: NUM_T_DENSE_TAPS_ULTRA,
            max_sparse_er: NUM_SPARSE_ER_TAPS_ULTRA,
            vf_iters: 3,
            ridge_rel: 1.0e-8,
            er_min_lag_samples: 48,
            core_os_delay_samples: crate::solver::eval::CORE_PDC_LIVE_2X as f64,
            bla_framing: None,
        }
    }
}

/// Fitted SONA v5.0 acoustic cascade `[g_0, T_dense, L_modal, T_sparse_ER]` and paired temporal seeds.
#[derive(Clone, Debug)]
pub struct ErbVectorFitResult {
    /// Algebraically factored scalar lag-0 gain `[L, R]` projected into `Strip 0` `W_ro`.
    pub g0_lr: [f64; 2],
    /// `true` when `g0_lr` factored cleanly within `Node 2` wire bounds; `false` when lag-0
    /// vanishes (zero-direct-tap stopband/bandpass) and routes to `Strip 0` SVF seeding.
    pub g0_factorizable: bool,
    /// Fitted monic `T_dense` Left FIR taps (`k = 1..=128`).
    pub t_dense_l: Box<[f64; NUM_T_DENSE_TAPS_ULTRA]>,
    /// Fitted monic `T_dense` Right FIR taps (`k = 1..=128`).
    pub t_dense_r: Box<[f64; NUM_T_DENSE_TAPS_ULTRA]>,
    /// Fitted energy-ranked AP-chained `L_modal` biquads (`[8, 16, 24, 32]` nested).
    pub l_modal: Box<[LModalBiquadF64; NUM_L_MODAL_BIQUADS_ULTRA]>,
    /// Fitted cascaded `T_sparse_ER` early reflections (`[8, 16, 24, 32]` nested).
    pub t_sparse_er: Box<[SparseErTapF64; NUM_SPARSE_ER_TAPS_ULTRA]>,
    /// Active count of fitted `T_sparse_ER` taps.
    pub active_er_count: usize,
    /// Full cepstrally detected `T_sparse_ER` candidate pool (up to `32`) for incremental tiers.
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

/// Evaluates the full SONA v5.0 Node 2 acoustic transfer function
/// $H_{\text{ac}}(e^{j\omega}) = (1 + T_{\text{sparse,ER}}(e^{j\omega}))(1 + T_{\text{dense}}(e^{j\omega}) + L_{\text{modal}}(e^{j\omega}))$
/// across `freqs_hz`.
#[must_use]
pub fn eval_acoustic_transfer_at_bins(
    t_dense_l: &[f64],
    t_dense_r: &[f64],
    l_modal: &[LModalBiquadF64],
    t_sparse_er: &[SparseErTapF64],
    freqs_hz: &[f64],
    sample_rate_hz: f64,
) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
    eval_acoustic_transfer_with_g0_at_bins(
        [1.0, 1.0],
        t_dense_l,
        t_dense_r,
        l_modal,
        t_sparse_er,
        freqs_hz,
        sample_rate_hz,
    )
}

/// Evaluates the scaled SONA v5.0 acoustic cascade
/// $H_{\text{ac},c}(e^{j\omega}) = g_{0,c}(1 + T_{\text{dense},c} + L_{\text{modal},c})(1 + T_{\text{sparse,ER},c})$
/// across `freqs_hz`.
#[must_use]
pub fn eval_acoustic_transfer_with_g0_at_bins(
    g0_lr: [f64; 2],
    t_dense_l: &[f64],
    t_dense_r: &[f64],
    l_modal: &[LModalBiquadF64],
    t_sparse_er: &[SparseErTapF64],
    freqs_hz: &[f64],
    sample_rate_hz: f64,
) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let n = freqs_hz.len();
    let (td_l, td_r) = eval_t_dense_at_freqs(t_dense_l, t_dense_r, freqs_hz, sample_rate_hz);
    let (lm_l, lm_r) = eval_l_modal_at_freqs(l_modal, freqs_hz, sample_rate_hz);
    let (er_l, er_r) = eval_sparse_er_at_freqs(t_sparse_er, freqs_hz, sample_rate_hz);
    let mut out_l = vec![[0.0_f64; 2]; n];
    let mut out_r = vec![[0.0_f64; 2]; n];
    for i in 0..n {
        let cab_lr = g0_lr[0] * (1.0 + td_l[i][0] + lm_l[i][0]);
        let cab_li = g0_lr[0] * (td_l[i][1] + lm_l[i][1]);
        let p_lr = 1.0 + er_l[i][0];
        let p_li = er_l[i][1];
        out_l[i] = [cab_lr * p_lr - cab_li * p_li, cab_lr * p_li + cab_li * p_lr];

        let cab_rr = g0_lr[1] * (1.0 + td_r[i][0] + lm_r[i][0]);
        let cab_ri = g0_lr[1] * (td_r[i][1] + lm_r[i][1]);
        let p_rr = 1.0 + er_r[i][0];
        let p_ri = er_r[i][1];
        out_r[i] = [cab_rr * p_rr - cab_ri * p_ri, cab_rr * p_ri + cab_ri * p_rr];
    }
    (out_l, out_r)
}

/// Runs `< 5 ms` `2,048`-bin ERB frequency-domain Sanathanan–Koerner / Vector Fitting to identify
/// `[T_dense, L_modal, T_sparse_ER]` from an empirical [`ErbSpectrum2048`].
pub fn fit_acoustic_erb_vector_fit(
    spec: &ErbSpectrum2048,
    cfg: &ErbVectorFitConfig,
) -> Result<ErbVectorFitResult, TrainError> {
    fit_acoustic_erb_vector_fit_with_audio(spec, None, None, cfg)
}

fn fit_acoustic_erb_vector_fit_with_audio(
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
    let n_modal = cfg.num_l_modal.min(NUM_L_MODAL_BIQUADS_ULTRA);
    let n_dense = cfg.num_t_dense.min(NUM_T_DENSE_TAPS_ULTRA);
    let max_er = cfg.max_sparse_er.min(NUM_SPARSE_ER_TAPS_ULTRA);
    let freqs = &spec.freqs_hz[..n];
    let h_l = &spec.h_l[..n];
    let h_r = &spec.h_r[..n];
    let weights = &spec.weights[..n];

    // 1. Isolate cascaded T_sparse_ER reflections directly via Oppenheim–Schafer homomorphic
    //    causal cepstral liftering BEFORE fitting L_modal so cabinet biquads never absorb echoes.
    //    Detect up to Ultra pool (32) and fit only the active `max_er` prefix on this tier.
    let detect_er = max_er > 0 && !spec.ir_l.is_empty() && !spec.ir_r.is_empty();
    let er_min_lag = cfg.er_min_lag_samples.max(n_dense + 4);
    let detected_er_pool = if detect_er {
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
    let er_taps: Vec<SparseErTapF64> = detected_er_pool;

    // 2. Relocate cabinet poles via notch-free WLS stereo estimate + T_dense-subtracted VF, then
    //    minimize `||(g_0 + T_dense_raw + L_modal_raw)(1 + T_er) - H_BLA||_W^2` via alternating
    //    ER damping GN, analytic `L_modal` pole GN, and coupled linear GN.
    let (mut cab_fit, mut er_taps) = if !er_taps.is_empty() {
        let mut cur_er = er_taps;
        // Pass 1: single-channel deconvolved VF poles (zero stereo comb mixing) -> stereo joint solve.
        let dec0 = deconvolve_er_per_channel(h_l, h_r, &cur_er, freqs, weights, sr);
        let use_r0 = dec0.w_r.iter().sum::<f64>() > dec0.w_l.iter().sum::<f64>() * 1.5;
        let (h_p0, w_p0) = if use_r0 {
            (&dec0.h_r, &dec0.w_r)
        } else {
            (&dec0.h_l, &dec0.w_l)
        };
        let poles0 = if n_modal > 0 {
            sk_solver::relocate_poles_vector_fitting(freqs, h_p0, w_p0, sr, n_modal, cfg.vf_iters)
        } else {
            Vec::new()
        };
        let mut cur_cab = deconv::fit_cab_modal_and_dense(
            &poles0,
            freqs,
            h_p0,
            h_p0,
            w_p0,
            sr,
            n_dense,
            cfg.ridge_rel,
        )?;
        let (hc_0_l, hc_0_r) = eval_cab_only(
            cur_cab.g0_lr,
            &cur_cab.t_dense_l,
            &cur_cab.t_dense_r,
            &cur_cab.l_modal,
            freqs,
            sr,
        );
        // Immediately unlock stereo L != R on raw undeconvolved H_BLA before refining ER damping.
        let init_stereo = kautz_map::solve_joint_cab_and_er_gains_erb(
            &poles0,
            freqs,
            &hc_0_l,
            &hc_0_r,
            h_l,
            h_r,
            &mut cur_er,
            weights,
            sr,
            n_dense,
            cfg.ridge_rel,
        )?;
        cur_cab.g0_lr = init_stereo.g0_lr;
        cur_cab.l_modal = init_stereo.l_modal;
        cur_cab.t_dense_l = init_stereo.t_dense_l;
        cur_cab.t_dense_r = init_stereo.t_dense_r;
        let (hc_0_l, hc_0_r) = eval_cab_only(
            cur_cab.g0_lr,
            &cur_cab.t_dense_l,
            &cur_cab.t_dense_r,
            &cur_cab.l_modal,
            freqs,
            sr,
        );
        // Refine stereo ER damping + gains against true stereo H_cab (L != R preserved).
        refine_sparse_er_damping_and_gains(
            &mut cur_er,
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
        )?;
        prune_and_sort_er_taps(&mut cur_er);

        // Pass 2: re-relocate cabinet poles on refined single-channel ER-deconvolved spectrum +
        // FIR-subtracted modal-only spectrum, then solve stereo directly on undeconvolved H_BLA.
        let dec1 = deconvolve_er_per_channel(h_l, h_r, &cur_er, freqs, weights, sr);
        let use_r1 = dec1.w_r.iter().sum::<f64>() > dec1.w_l.iter().sum::<f64>() * 1.5;
        let (h_p1, w_p1) = if use_r1 {
            (&dec1.h_r, &dec1.w_r)
        } else {
            (&dec1.h_l, &dec1.w_l)
        };
        let mut poles_cur = if n_modal > 0 {
            let p1 = sk_solver::relocate_poles_vector_fitting(
                freqs,
                h_p1,
                w_p1,
                sr,
                n_modal,
                cfg.vf_iters,
            );
            let tmp_cab = deconv::fit_cab_modal_and_dense(
                &p1,
                freqs,
                h_p1,
                h_p1,
                w_p1,
                sr,
                n_dense,
                cfg.ridge_rel,
            )?;
            let (td_sel, _) =
                eval_t_dense_at_freqs(&tmp_cab.t_dense_l, &tmp_cab.t_dense_r, freqs, sr);
            let g0_p1 = tmp_cab.g0_lr[0];
            let mod_only: Vec<[f64; 2]> = (0..n)
                .map(|i| [h_p1[i][0] - td_sel[i][0] - g0_p1, h_p1[i][1] - td_sel[i][1]])
                .collect();
            sk_solver::relocate_poles_vector_fitting(
                freqs,
                &mod_only,
                w_p1,
                sr,
                n_modal,
                cfg.vf_iters,
            )
        } else {
            Vec::new()
        };
        cur_cab = deconv::fit_cab_modal_and_dense(
            &poles_cur,
            freqs,
            h_p1,
            h_p1,
            w_p1,
            sr,
            n_dense,
            cfg.ridge_rel,
        )?;
        // Keep `poles_cur` synchronized with the energy-ranked pole order returned by `fit_cab_modal_and_dense`.
        poles_cur = cur_cab
            .l_modal
            .iter()
            .map(|b| {
                let fc = 2.0_f64.powf(b.log2_fc_hz).clamp(15.0, 0.47 * sr);
                RelocatedModalPole {
                    g: (core::f64::consts::PI * fc / sr).tan(),
                    log2_fc_hz: b.log2_fc_hz,
                    k: b.k,
                }
            })
            .collect();

        let mut best_cab = cur_cab.clone();
        let mut best_er = cur_er.clone();
        let mut best_err = complex_fit_metrics_raw(
            best_cab.g0_lr,
            &best_cab.t_dense_l,
            &best_cab.t_dense_r,
            &best_cab.l_modal,
            &best_er,
            freqs,
            h_l,
            h_r,
            weights,
            sr,
        )
        .0;

        for _sweep in 0..6 {
            // A. Coupled linear Gauss–Newton solve for (g_0, L_modal weights, T_dense, delta_g_er).
            let (hc_cur_l, hc_cur_r) = eval_cab_only(
                cur_cab.g0_lr,
                &cur_cab.t_dense_l,
                &cur_cab.t_dense_r,
                &cur_cab.l_modal,
                freqs,
                sr,
            );
            let joint = kautz_map::solve_joint_cab_and_er_gains_erb(
                &poles_cur,
                freqs,
                &hc_cur_l,
                &hc_cur_r,
                h_l,
                h_r,
                &mut cur_er,
                weights,
                sr,
                n_dense,
                cfg.ridge_rel,
            )?;
            cur_cab.g0_lr = joint.g0_lr;
            cur_cab.l_modal = joint.l_modal;
            cur_cab.t_dense_l = joint.t_dense_l;
            cur_cab.t_dense_r = joint.t_dense_r;
            prune_and_sort_er_taps(&mut cur_er);

            // B. Refine L_modal pole coordinates (ln g, k) directly on exact cascade objective!
            if !cur_cab.l_modal.is_empty() {
                let (mut td_l, mut td_r) =
                    eval_t_dense_at_freqs(&cur_cab.t_dense_l, &cur_cab.t_dense_r, freqs, sr);
                let g0_off_l = cur_cab.g0_lr[0] - 1.0;
                let g0_off_r = cur_cab.g0_lr[1] - 1.0;
                for i in 0..n {
                    td_l[i][0] += g0_off_l;
                    td_r[i][0] += g0_off_r;
                }
                let (er_l, er_r) = eval_sparse_er_at_freqs(&cur_er, freqs, sr);
                kautz_map::refine_l_modal_poles_gn(
                    &mut cur_cab.l_modal,
                    &kautz_map::ModalPoleGnCtx {
                        freqs_hz: freqs,
                        t_dense_l: &td_l,
                        t_dense_r: &td_r,
                        er_l: &er_l,
                        er_r: &er_r,
                        h_bla_l: h_l,
                        h_bla_r: h_r,
                        weights,
                        sample_rate_hz: sr,
                        num_iters: 4,
                    },
                )?;
                poles_cur = cur_cab
                    .l_modal
                    .iter()
                    .map(|b| {
                        let fc = 2.0_f64.powf(b.log2_fc_hz).clamp(15.0, 0.47 * sr);
                        RelocatedModalPole {
                            g: (core::f64::consts::PI * fc / sr).tan(),
                            log2_fc_hz: b.log2_fc_hz,
                            k: b.k,
                        }
                    })
                    .collect();
            }

            // C. Refine ER damping poles & stereo gains at updated H_cab.
            let (hc_after_l, hc_after_r) = eval_cab_only(
                cur_cab.g0_lr,
                &cur_cab.t_dense_l,
                &cur_cab.t_dense_r,
                &cur_cab.l_modal,
                freqs,
                sr,
            );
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

            // D. Lock (g_0, L_modal weights, T_dense, delta_g_er) at updated poles & damping.
            let joint_lock = kautz_map::solve_joint_cab_and_er_gains_erb(
                &poles_cur,
                freqs,
                &hc_after_l,
                &hc_after_r,
                h_l,
                h_r,
                &mut cur_er,
                weights,
                sr,
                n_dense,
                cfg.ridge_rel,
            )?;
            cur_cab.g0_lr = joint_lock.g0_lr;
            cur_cab.l_modal = joint_lock.l_modal;
            cur_cab.t_dense_l = joint_lock.t_dense_l;
            cur_cab.t_dense_r = joint_lock.t_dense_r;

            let err_cur = complex_fit_metrics_raw(
                cur_cab.g0_lr,
                &cur_cab.t_dense_l,
                &cur_cab.t_dense_r,
                &cur_cab.l_modal,
                &cur_er,
                freqs,
                h_l,
                h_r,
                weights,
                sr,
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
        (best_cab, best_er)
    } else {
        let cab_pure = fit_refined_cabinet(
            freqs,
            h_l,
            h_r,
            weights,
            sr,
            n_modal,
            n_dense,
            cfg.vf_iters,
            cfg.ridge_rel,
        )?;
        (cab_pure, Vec::new())
    };

    // 3. Algebraic lag-0 factorization into Strip 0 scalar gain `g0_lr` and wire-bounded monic
    //    Node 2 `(1 + T_dense + L_modal)`. Keep full refined ER pool for higher-tier unlocking
    //    while slicing `er_taps` strictly to this tier's `max_er` prefix (`Arena 0` = 8 taps).
    let (g0_lr, g0_factorizable) =
        normalize_cab_with_g0(&mut cab_fit, &mut er_taps, h_l, h_r, weights);

    let er_pool = if g0_factorizable {
        prune_and_sort_er_taps(&mut er_taps);
        er_taps.clone()
    } else {
        Vec::new()
    };
    er_taps.truncate(max_er);

    let (complex_fit_err_db, ltas_max_err_db, max_mag_err_db) = if g0_factorizable {
        complex_fit_metrics(
            g0_lr,
            &cab_fit.t_dense_l,
            &cab_fit.t_dense_r,
            &cab_fit.l_modal,
            &er_taps,
            freqs,
            h_l,
            h_r,
            weights,
            sr,
        )
    } else {
        (0.0, 0.0, 0.0)
    };

    let mut t_dense_l = Box::new([0.0_f64; NUM_T_DENSE_TAPS_ULTRA]);
    let mut t_dense_r = Box::new([0.0_f64; NUM_T_DENSE_TAPS_ULTRA]);
    for i in 0..cab_fit.t_dense_l.len().min(NUM_T_DENSE_TAPS_ULTRA) {
        t_dense_l[i] = cab_fit.t_dense_l[i];
        t_dense_r[i] = cab_fit.t_dense_r[i];
    }
    let mut l_modal = Box::new([LModalBiquadF64::default(); NUM_L_MODAL_BIQUADS_ULTRA]);
    for i in 0..cab_fit.l_modal.len().min(NUM_L_MODAL_BIQUADS_ULTRA) {
        l_modal[i] = cab_fit.l_modal[i];
    }
    let mut t_sparse_er = Box::new([SparseErTapF64::default(); NUM_SPARSE_ER_TAPS_ULTRA]);
    let active_er_count = er_taps.len().min(NUM_SPARSE_ER_TAPS_ULTRA);
    for i in 0..active_er_count {
        t_sparse_er[i] = er_taps[i];
    }

    Ok(ErbVectorFitResult {
        g0_lr,
        g0_factorizable,
        t_dense_l,
        t_dense_r,
        l_modal,
        t_sparse_er,
        active_er_count,
        er_pool,
        ssm_lfo_seed: None,
        op_t_delay_seeds_48k: Vec::new(),
        complex_fit_err_db,
        ltas_max_err_db,
        max_mag_err_db,
    })
}

/// Executes Pass-1 acoustic + temporal seeding on aligned stereo audio, applying fitted
/// `[T_dense, L_modal, T_sparse_ER]` plus `524,288`-pt GCC-PHAT delay seeds and `SSM-LFO`
/// modulation/shimmer seeds directly onto `model`.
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
    // Strip the known core oversampling PDC (`16` samples in Live 2x, `2` in 1x bypass) before
    // estimating H_BLA so Node 2's T_dense / L_modal / T_sparse_ER fit at exact zero lag relative
    // to `u_1x[n - PDC]` / `s_core[n]`.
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
    let mut fit = fit_acoustic_erb_vector_fit_with_audio(&spec, Some(dl_ac), Some(tl_ac), cfg)?;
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

    *model.t_dense_l = *fit.t_dense_l;
    *model.t_dense_r = *fit.t_dense_r;
    *model.l_modal = *fit.l_modal;
    *model.t_sparse_er = *fit.t_sparse_er;
    if fit.g0_factorizable {
        crate::solver::booster::set_strip_unity_passthrough_with_gain(
            &mut model.strips[0],
            fit.g0_lr,
        );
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
        let mut target_model = SonaV5ModelF64::new(sr);
        target_model.oversample_factor = 1;
        target_model.strips[0].w_in_mid = [1.0, 0.0, 0.0, 0.0];
        target_model.strips[0].w_in_side = [1.0, 0.0, 0.0, 0.0];
        for c in 0..4 {
            target_model.strips[0].stages_l[c].c_u = [1.0, 0.0, 0.0, 0.0];
            target_model.strips[0].stages_s[c].lin_mix = [1.0; 4];
        }
        target_model.strips[0].w_ro_lr[0][12] = 1.0;
        target_model.strips[0].w_ro_lr[1][12] = 1.0;

        let modal_specs = [
            (110.0_f64, 0.22_f64, 0.28_f64, -0.18_f64),
            (265.0, 0.16, -0.22, 0.24),
            (640.0, 0.14, 0.19, 0.21),
            (1_380.0, 0.18, -0.25, -0.15),
            (2_950.0, 0.20, 0.17, -0.22),
            (5_800.0, 0.26, -0.14, 0.16),
        ];
        for (j, &(fc, k, wlp, wbp)) in modal_specs.iter().enumerate() {
            target_model.l_modal[j] = LModalBiquadF64 {
                log2_fc_hz: fc.log2(),
                k,
                b_gamma: 1.0,
                w_lp_l: wlp,
                w_lp_r: wlp * 0.92,
                w_bp_l: wbp,
                w_bp_r: wbp * 1.05,
                ..LModalBiquadF64::default()
            };
        }
        for k in 0..16 {
            let decay = 0.12 * (-0.28 * (k as f64)).exp() * ((k as f64) * 0.9 + 0.4).cos();
            target_model.t_dense_l[k] = decay;
            target_model.t_dense_r[k] = decay * 0.95;
        }
        let er_specs = [
            (112.0_f64, 0.24_f64, 0.20_f64, 5_500.0_f64),
            (198.0, -0.18, 0.16, 4_200.0),
            (340.0, 0.14, -0.15, 3_600.0),
            (520.0, -0.11, -0.10, 2_800.0),
            (780.0, 0.08, 0.09, 2_400.0),
            (940.0, -0.06, 0.07, 1_900.0),
        ];
        for (r, &(d, gl, gr, fc)) in er_specs.iter().enumerate() {
            target_model.t_sparse_er[r] = SparseErTapF64 {
                delay_samples_48k: d,
                gain_l: gl,
                gain_r: gr,
                damp_log2_fc_hz: fc.log2(),
            };
        }

        let freqs = build_erb_frequency_grid(sr, NUM_ERB_VF_BINS);
        // 1. Verify pure cabinet (L_modal + T_dense, zero ER) clears <= -55 dB.
        let (h_cab_only_l, h_cab_only_r) = eval_acoustic_transfer_at_bins(
            target_model.t_dense_l.as_slice(),
            target_model.t_dense_r.as_slice(),
            target_model.l_modal.as_slice(),
            &[],
            &freqs,
            sr,
        );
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
            num_l_modal: 16,
            num_t_dense: 64,
            max_sparse_er: 0,
            ..ErbVectorFitConfig::default()
        };
        let cab_res = fit_acoustic_erb_vector_fit(&cab_spec, &cab_cfg).unwrap();
        assert!(
            cab_res.complex_fit_err_db <= -55.0,
            "pure cab fit expected <= -55 dB, got {:.2} dB (max_mag={:.4} dB)",
            cab_res.complex_fit_err_db,
            cab_res.max_mag_err_db
        );

        // 2. Verify full modal cabinet + damped stereo room ER clears <= -50 dB & <= 0.02 dB.
        let (h_l, h_r) = eval_acoustic_transfer_at_bins(
            target_model.t_dense_l.as_slice(),
            target_model.t_dense_r.as_slice(),
            target_model.l_modal.as_slice(),
            target_model.t_sparse_er.as_slice(),
            &freqs,
            sr,
        );
        let n_ir = 4_096_usize;
        let uniform_freqs: Vec<f64> = (0..=n_ir / 2)
            .map(|k| (k as f64) * sr / (n_ir as f64))
            .collect();
        let (uh_l, uh_r) = eval_acoustic_transfer_at_bins(
            target_model.t_dense_l.as_slice(),
            target_model.t_dense_r.as_slice(),
            target_model.l_modal.as_slice(),
            target_model.t_sparse_er.as_slice(),
            &uniform_freqs,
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
            num_l_modal: 16,
            num_t_dense: 64,
            max_sparse_er: 16,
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

        // 3. Verify full audio-entry seeding API on broadband stereo audio.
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
}
