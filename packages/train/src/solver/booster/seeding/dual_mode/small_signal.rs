//! Deterministic `1e-6` broadband small-signal probe and Welch `40 Hz..20 kHz` passband
//! magnitude parity evaluator between `Live 2x` and `Master 4x` (`ADR-0030`, `REQ-5.5 < 0.06 dB`).

use dnam_vm::bin::DnamBinView;
use dnam_vm::{SonaVm, Tier};

use crate::losses::fft::{Radix2FftPlan, build_hann_window, compute_welch_seg_starts};
use crate::math::DefaultMathBackend;
use crate::solver::model::{SonaV5ModelF64, encode_v5_model_to_dnam_bin};

const SMALL_SIGNAL_EVAL_LEN: usize = 2_048;
const SMALL_SIGNAL_EVAL_WARMUP: usize = 256;

const _: () = assert!(SMALL_SIGNAL_EVAL_LEN > SMALL_SIGNAL_EVAL_WARMUP + 256);

pub(super) fn build_deterministic_small_signal_1e6_probe(
    len: usize,
    sample_rate_hz: f64,
    is_stereo: bool,
) -> (Vec<f64>, Vec<f64>) {
    let make_ch = |mut prng: u64| -> Vec<f64> {
        let mut next_angle = || -> f64 {
            prng = prng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (((prng >> 33) as f64) / ((1_u64 << 31) as f64)) * core::f64::consts::TAU
        };
        if len.is_power_of_two()
            && let Ok(plan) = Radix2FftPlan::new(len)
        {
            let sr = sample_rate_hz.max(8_000.0);
            let df = sr / (len as f64);
            let k_lo = ((40.0 / df).ceil() as usize).max(1);
            let k_hi = ((19_500.0_f64.min(0.45 * sr) / df).floor() as usize).min(len / 2 - 1);
            let mut re = vec![0.0_f64; len];
            let mut im = vec![0.0_f64; len];
            for k in k_lo..=k_hi {
                let ph = next_angle();
                let (s, c) = ph.sin_cos();
                re[k] = c;
                im[k] = s;
                re[len - k] = c;
                im[len - k] = -s;
            }
            plan.ifft_in_place(&mut re, &mut im);
            let rms = (re.iter().map(|&v| v * v).sum::<f64>() / (len as f64)).sqrt();
            let scale = if rms > 1.0e-18 {
                (1.0e-6 / 3.0_f64.sqrt()) / rms
            } else {
                0.0
            };
            for v in &mut re {
                *v *= scale;
            }
            return re;
        }
        (0..len)
            .map(|_| {
                prng = prng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (((prng >> 33) as f64) / ((1_u64 << 31) as f64) - 1.0) * 1.0e-6
            })
            .collect()
    };
    let l = make_ch(0x55AA_1234_9E37_79B9_u64);
    let r = if is_stereo {
        make_ch(0x9E37_79B9_55AA_1234_u64)
    } else {
        l.clone()
    };
    (l, r)
}

/// Measures fast (`< 0.5 ms`) single-weight `REQ-5.5` `40 Hz..20 kHz` small-signal (`1e-6`)
/// broadband Welch passband magnitude parity in dB between `Live 2x` and `Master 4x` on `model`.
pub(in crate::solver::booster) fn eval_small_signal_live_master_parity_db(
    model: &SonaV5ModelF64,
    tier: Tier,
    sample_rate_hz: f64,
    oversample_factor: u16,
    is_stereo: bool,
) -> Option<f64> {
    if oversample_factor < 2 || sample_rate_hz > 100_000.0 {
        return None;
    }
    let bin = encode_v5_model_to_dnam_bin(model, tier).ok()?;
    let view = DnamBinView::parse(&bin).ok()?;
    let (pl, pr) = build_deterministic_small_signal_1e6_probe(
        SMALL_SIGNAL_EVAL_LEN,
        sample_rate_hz,
        is_stereo,
    );
    let render_mode = |offline: bool| -> Option<(Vec<f64>, Vec<f64>)> {
        let mut vm = SonaVm::<DefaultMathBackend>::from_view_owned(
            &view,
            tier,
            sample_rate_hz as f32,
            offline,
        )
        .ok()?;
        let lat = vm.get_latency_samples();
        let n_pad = SMALL_SIGNAL_EVAL_LEN + lat;
        let mut in_l = Vec::with_capacity(n_pad);
        let mut in_r = Vec::with_capacity(n_pad);
        in_l.extend(pl.iter().map(|&v| v as f32));
        in_r.extend(pr.iter().map(|&v| v as f32));
        in_l.resize(n_pad, 0.0);
        in_r.resize(n_pad, 0.0);
        let mut ol = vec![0.0_f32; n_pad];
        let mut or = vec![0.0_f32; n_pad];
        vm.process_block(&in_l, &in_r, &mut ol, &mut or).ok()?;
        Some((
            ol[lat + SMALL_SIGNAL_EVAL_WARMUP..lat + SMALL_SIGNAL_EVAL_LEN]
                .iter()
                .map(|&v| f64::from(v))
                .collect(),
            or[lat + SMALL_SIGNAL_EVAL_WARMUP..lat + SMALL_SIGNAL_EVAL_LEN]
                .iter()
                .map(|&v| f64::from(v))
                .collect(),
        ))
    };
    let (ll, lr) = render_mode(false)?;
    let (ml, mr) = render_mode(true)?;
    let n_act = ll.len().min(ml.len());
    if n_act < 256 {
        return Some(0.0);
    }
    let n_fft = 1_024_usize.min(n_act.next_power_of_two());
    let plan = Radix2FftPlan::new(n_fft).ok()?;
    let (win, _) = build_hann_window(n_fft);
    let starts = if n_act <= n_fft {
        vec![0_usize]
    } else {
        compute_welch_seg_starts(n_act, n_fft).1
    };
    let half = n_fft / 2;
    let mut p_live = vec![0.0_f64; half + 1];
    let mut p_mast = vec![0.0_f64; half + 1];
    let (mut l_re, mut l_im) = (vec![0.0_f64; n_fft], vec![0.0_f64; n_fft]);
    let (mut m_re, mut m_im) = (vec![0.0_f64; n_fft], vec![0.0_f64; n_fft]);
    for &st in &starts {
        l_re.fill(0.0);
        l_im.fill(0.0);
        m_re.fill(0.0);
        m_im.fill(0.0);
        let lim = (st + n_fft).min(n_act) - st;
        for i in 0..lim {
            let w = win[i];
            let idx = st + i;
            l_re[i] = ll[idx] * w;
            l_im[i] = if is_stereo { lr[idx] } else { ll[idx] } * w;
            m_re[i] = ml[idx] * w;
            m_im[i] = if is_stereo { mr[idx] } else { ml[idx] } * w;
        }
        plan.fft_in_place(&mut l_re, &mut l_im);
        plan.fft_in_place(&mut m_re, &mut m_im);
        for k in 0..=half {
            let km = if k == 0 || k == half { k } else { n_fft - k };
            let ll_re = 0.5 * (l_re[k] + l_re[km]);
            let ll_im = 0.5 * (l_im[k] - l_im[km]);
            let lr_re = 0.5 * (l_im[k] + l_im[km]);
            let lr_im = 0.5 * (l_re[km] - l_re[k]);
            p_live[k] += ll_re * ll_re + ll_im * ll_im + lr_re * lr_re + lr_im * lr_im;

            let ml_re = 0.5 * (m_re[k] + m_re[km]);
            let ml_im = 0.5 * (m_im[k] - m_im[km]);
            let mr_re = 0.5 * (m_im[k] + m_im[km]);
            let mr_im = 0.5 * (m_re[km] - m_re[k]);
            p_mast[k] += ml_re * ml_re + ml_im * ml_im + mr_re * mr_re + mr_im * mr_im;
        }
    }
    let df = sample_rate_hz / (n_fft as f64);
    let k_lo = ((40.0 / df).ceil() as usize).max(1);
    let k_hi = ((20_000.0 / df).floor() as usize).min(half);
    let peak_p = p_mast[k_lo..=k_hi].iter().copied().fold(0.0_f64, f64::max);
    if peak_p <= 1.0e-24 {
        return Some(0.0);
    }
    let floor = peak_p * 1.0e-3;
    let mut sum_w = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for k in k_lo..=k_hi {
        if p_mast[k] >= floor && p_live[k] > 1.0e-30 {
            let db = 10.0 * (p_live[k] / p_mast[k]).log10();
            sum_w += p_mast[k];
            sum_sq += p_mast[k] * db * db;
        }
    }
    Some(if sum_w <= 1.0e-30 {
        0.0
    } else {
        (sum_sq / sum_w).sqrt()
    })
}
