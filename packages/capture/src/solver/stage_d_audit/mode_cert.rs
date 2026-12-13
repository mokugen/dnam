#![forbid(unsafe_code)]
//! Mode-Matched `Live 2x` / `Master 4x` Certification, `REQ-5.5` Single-Weight Passband Parity,
//! and ITU-R BS.1770-4 K-Weighted Integrated Loudness (`solver::stage_d_audit::mode_cert`).
//!
//! Canonical References:
//! - `docs/specs/training/webgpu_and_varpro_solver.md` (`ref[train.pipeline.host-parity-and-export]`)
//! - `docs/specs/architecture/psychoacoustic_quality_and_tiers.md` (`ref[qual.tiers.stratification]`)

use dnam_engine::schema::DnamError;
use dnam_train::losses::fft::{Radix2FftPlan, build_hann_window, compute_welch_seg_starts};
use dnam_vm::bin::DnamBinView;
use dnam_vm::math::DefaultMathBackend;
use dnam_vm::{SonaVm, Tier};

use crate::solver::canonical_eval_warmup;

/// Canonical `REQ-5.5` single-weight `Live 2x <-> Master 4x` passband (`0..20 kHz`) magnitude
/// parity ceiling (`0.06 dB`, `DECIM47_LIVE` / `DECIM63_MASTER` sinc-equalized passband bound).
pub const REQ_5_5_LIVE_MASTER_PARITY_MAX_DB: f64 = 0.06;

/// Returns the canonical SONA v5.0 certification render mode (`offline_bounce`):
/// - `Tier::Lite` & `Tier::Full` -> `false` (`RenderMode::Live`, `DECIM47_LIVE`, `PDC = 20/20/3`)
/// - `Tier::Pro` & `Tier::Ultra` -> `true` (`RenderMode::Master`, `DECIM63_MASTER`, `PDC = 38/32/3`)
#[inline]
#[must_use]
pub const fn certification_offline_bounce_for_tier(tier: Tier) -> bool {
    matches!(tier, Tier::Pro | Tier::Ultra)
}

#[inline]
fn map_stage_err(err: impl core::fmt::Display) -> DnamError {
    DnamError::SchemaValidationError(format!("{err}"))
}

/// Computes ITU-R BS.1770-4 K-weighted integrated loudness in LUFS
/// (`ref[train.pipeline.host-parity-and-export]`).
fn compute_itu_bs1770_lufs(l: &[f64], r: &[f64], sample_rate_hz: f64) -> f64 {
    let n = l.len().min(r.len());
    if n == 0 || !sample_rate_hz.is_finite() || sample_rate_hz < 8_000.0 {
        return -120.0;
    }
    // Stage 1 (pre-filter high shelf, +4 dB @ 1681.97 Hz) & Stage 2 (RLB high-pass @ 38.14 Hz)
    // via bilinear transform from ITU-R BS.1770-4 continuous-time s-plane prototypes.
    let fs = sample_rate_hz;
    let k1 = (core::f64::consts::PI * 1_681.974_450_955_533 / fs).tan();
    let v_h = 10.0_f64.powf(3.999_843_853_973_347 / 20.0);
    let v_b = v_h.powf(0.499_666_774_154_541_6);
    let q1 = 0.707_175_236_955_419_6;
    let a0_1 = 1.0 + k1 / q1 + k1 * k1;
    let b0_1 = (v_h + v_b * k1 / q1 + k1 * k1) / a0_1;
    let b1_1 = 2.0 * (k1 * k1 - v_h) / a0_1;
    let b2_1 = (v_h - v_b * k1 / q1 + k1 * k1) / a0_1;
    let a1_1 = 2.0 * (k1 * k1 - 1.0) / a0_1;
    let a2_1 = (1.0 - k1 / q1 + k1 * k1) / a0_1;

    let k2 = (core::f64::consts::PI * 38.135_470_876_024_44 / fs).tan();
    let q2 = 0.500_327_037_323_877_3;
    let a0_2 = 1.0 + k2 / q2 + k2 * k2;
    let b0_2 = 1.0 / a0_2;
    let b1_2 = -2.0 / a0_2;
    let b2_2 = 1.0 / a0_2;
    let a1_2 = 2.0 * (k2 * k2 - 1.0) / a0_2;
    let a2_2 = (1.0 - k2 / q2 + k2 * k2) / a0_2;

    let filter_ch = |xs: &[f64]| -> Vec<f64> {
        let mut out = Vec::with_capacity(n);
        let (mut z1a, mut z2a) = (0.0_f64, 0.0_f64);
        let (mut z1b, mut z2b) = (0.0_f64, 0.0_f64);
        for &x in &xs[..n] {
            let y1 = b0_1 * x + z1a;
            z1a = b1_1 * x - a1_1 * y1 + z2a;
            z2a = b2_1 * x - a2_1 * y1;
            let y2 = b0_2 * y1 + z1b;
            z1b = b1_2 * y1 - a1_2 * y2 + z2b;
            z2b = b2_2 * y1 - a2_2 * y2;
            out.push(y2);
        }
        out
    };

    let kl = filter_ch(l);
    let kr = filter_ch(r);
    let win = ((0.400 * fs).round() as usize).max(1);
    let hop = ((0.100 * fs).round() as usize).max(1);

    let mut block_z = Vec::new();
    if n < win {
        let mean_sq = (kl.iter().map(|&v| v * v).sum::<f64>()
            + kr.iter().map(|&v| v * v).sum::<f64>())
            / (n as f64);
        if mean_sq > 1.0e-18 {
            block_z.push(mean_sq);
        }
    } else {
        let mut start = 0_usize;
        while start + win <= n {
            let sum_sq: f64 = kl[start..start + win]
                .iter()
                .zip(&kr[start..start + win])
                .map(|(&a, &b)| a * a + b * b)
                .sum();
            block_z.push(sum_sq / (win as f64));
            start += hop;
        }
    }

    // Absolute gate (-70 LKFS) -> relative gate (Gamma_r = L_ungated - 10 LU).
    let abs_thresh = 10.0_f64.powf((-70.0 + 0.691) / 10.0);
    let above_abs: Vec<f64> = block_z
        .iter()
        .copied()
        .filter(|&z| z.is_finite() && z > abs_thresh)
        .collect();
    if above_abs.is_empty() {
        return -120.0;
    }
    let mean_abs = above_abs.iter().sum::<f64>() / (above_abs.len() as f64);
    let rel_thresh = mean_abs * 0.1; // -10 LU power ratio
    let above_rel: Vec<f64> = above_abs.into_iter().filter(|&z| z > rel_thresh).collect();
    if above_rel.is_empty() {
        return -120.0;
    }
    let mean_rel = above_rel.iter().sum::<f64>() / (above_rel.len() as f64);
    (-0.691 + 10.0 * mean_rel.max(1.0e-18).log10()).max(-120.0)
}

/// Computes ITU-R BS.1770-4 K-weighted integrated loudness in LUFS (`ref[train.pipeline.host-parity-and-export]`).
#[must_use]
pub fn compute_integrated_lufs(samples_lr: &[[f32; 2]], sample_rate_hz: u32) -> f64 {
    if samples_lr.is_empty() {
        return -120.0;
    }
    let sr = f64::from(sample_rate_hz.clamp(8_000, 384_000));
    let l: Vec<f64> = samples_lr
        .iter()
        .map(|lr| {
            if lr[0].is_finite() {
                f64::from(lr[0])
            } else {
                0.0
            }
        })
        .collect();
    let r: Vec<f64> = samples_lr
        .iter()
        .map(|lr| {
            if lr[1].is_finite() {
                f64::from(lr[1])
            } else {
                0.0
            }
        })
        .collect();
    compute_itu_bs1770_lufs(&l, &r, sr)
}

pub(super) fn render_vm_tier_mode(
    view: &DnamBinView<'_>,
    tier: Tier,
    offline_bounce: bool,
    in_l: &[f32],
    in_r: &[f32],
) -> Result<(Vec<f32>, Vec<f32>), DnamError> {
    let len = in_l.len().min(in_r.len());
    let max_t = view.retained_tier;
    let eff_tier = if tier.index() <= max_t.index() {
        tier
    } else {
        max_t
    };
    let mut vm =
        SonaVm::<DefaultMathBackend>::from_view_owned(view, eff_tier, 48_000.0, offline_bounce)
            .map_err(map_stage_err)?;
    let lat = vm.get_latency_samples();
    let mut pad_in_l = in_l[..len].to_vec();
    pad_in_l.resize(len + lat, 0.0);
    let mut pad_in_r = in_r[..len].to_vec();
    pad_in_r.resize(len + lat, 0.0);
    let (mut pad_out_l, mut pad_out_r) = (vec![0.0_f32; len + lat], vec![0.0_f32; len + lat]);
    vm.process_block(&pad_in_l, &pad_in_r, &mut pad_out_l, &mut pad_out_r)
        .map_err(map_stage_err)?;
    Ok((
        pad_out_l[lat..lat + len].to_vec(),
        pad_out_r[lat..lat + len].to_vec(),
    ))
}

/// Computes the power-weighted Welch `40 Hz..20 kHz` passband RMS magnitude delta in dB
/// between two rendered stereo/mono buffers (`live` vs `mast`) at `48 kHz` (`REQ-5.5`).
fn compute_welch_passband_parity_db(
    live_l: &[f32],
    live_r: &[f32],
    mast_l: &[f32],
    mast_r: &[f32],
    mono_out: bool,
) -> Result<f64, DnamError> {
    let n_act = live_l
        .len()
        .min(live_r.len())
        .min(mast_l.len())
        .min(mast_r.len());
    if n_act <= 64 {
        return Ok(0.0);
    }

    let live_e: f64 = live_l[..n_act]
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum();
    let mast_e: f64 = mast_l[..n_act]
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum();
    if live_e <= 1.0e-24 && mast_e <= 1.0e-24 {
        return Ok(0.0);
    }

    let n_fft = n_act.min(2_048).next_power_of_two().clamp(256, 2_048);
    let seg_len = n_act.min(n_fft);
    let plan = Radix2FftPlan::new(n_fft).map_err(map_stage_err)?;
    let (win, _) = build_hann_window(seg_len);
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
        let lim = (st + seg_len).min(n_act) - st;
        for i in 0..lim {
            let w = win[i];
            let idx = st + i;
            l_re[i] = f64::from(live_l[idx]) * w;
            l_im[i] = f64::from(if mono_out { live_l[idx] } else { live_r[idx] }) * w;
            m_re[i] = f64::from(mast_l[idx]) * w;
            m_im[i] = f64::from(if mono_out { mast_l[idx] } else { mast_r[idx] }) * w;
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

    let df = 48_000.0 / (n_fft as f64);
    let k_lo = ((40.0 / df).ceil() as usize).max(1);
    let k_hi = ((20_000.0 / df).floor() as usize).min(half);
    let peak_p = p_mast[k_lo..=k_hi].iter().copied().fold(0.0_f64, f64::max);
    if peak_p <= 1.0e-24 {
        return Ok(0.0);
    }
    let active_floor = peak_p * 1.0e-3; // -30 dB passband floor
    let mut sum_w = 0.0_f64;
    let mut sum_sq_db = 0.0_f64;
    for k in k_lo..=k_hi {
        if p_mast[k] >= active_floor && p_live[k] > 1.0e-30 {
            let db_diff = 10.0 * (p_live[k] / p_mast[k]).log10();
            sum_w += p_mast[k];
            sum_sq_db += p_mast[k] * db_diff * db_diff;
        }
    }
    if sum_w <= 1.0e-30 {
        Ok(0.0)
    } else {
        Ok((sum_sq_db / sum_w).sqrt())
    }
}

/// Measures single-weight `REQ-5.5` `RenderMode::Live` vs `RenderMode::Master` `40 Hz..20 kHz`
/// active passband magnitude parity delta in dB (`< 0.06 dB` contract across `DECIM47_LIVE` and
/// `DECIM63_MASTER`).
pub fn measure_live_master_passband_parity_db(
    dnam_bin: &[u8],
    tier: Tier,
    dry_lr: &[[f32; 2]],
    mono_out: bool,
    dual_in: bool,
) -> Result<f64, DnamError> {
    let view = DnamBinView::parse(dnam_bin).map_err(map_stage_err)?;
    let len = dry_lr.len().min(8_192);
    let warmup = canonical_eval_warmup(len).min(len.saturating_sub(1));
    if len <= warmup + 64 {
        return Ok(0.0);
    }
    let keep_in_r = dual_in || !mono_out;
    let in_l: Vec<f32> = dry_lr[..len].iter().map(|lr| lr[0]).collect();
    let in_r: Vec<f32> = dry_lr[..len]
        .iter()
        .map(|lr| if keep_in_r { lr[1] } else { lr[0] })
        .collect();
    let (live_l, live_r) = render_vm_tier_mode(&view, tier, false, &in_l, &in_r)?;
    let (mast_l, mast_r) = render_vm_tier_mode(&view, tier, true, &in_l, &in_r)?;

    compute_welch_passband_parity_db(
        &live_l[warmup..len],
        &live_r[warmup..len],
        &mast_l[warmup..len],
        &mast_r[warmup..len],
        mono_out,
    )
}

#[cfg(test)]
mod tests {
    use dnam_train::{SonaV5ModelF64, encode_v5_model_to_dnam_bin};

    use super::*;

    #[test]
    fn test_mode_matched_tier_dispatch_and_lufs_guards() {
        assert!(!certification_offline_bounce_for_tier(Tier::Lite));
        assert!(!certification_offline_bounce_for_tier(Tier::Full));
        assert!(certification_offline_bounce_for_tier(Tier::Pro));
        assert!(certification_offline_bounce_for_tier(Tier::Ultra));
        assert_eq!(compute_integrated_lufs(&[], 48_000), -120.0);
        assert_eq!(
            compute_itu_bs1770_lufs(&[0.0; 16], &[0.0; 16], 48_000.0),
            -120.0
        );
        let tone: Vec<[f32; 2]> = (0..24_000)
            .map(|i| {
                let s = 0.5 * (core::f32::consts::TAU * 997.0 * (i as f32) / 48_000.0).sin();
                [s, s]
            })
            .collect();
        let lufs = compute_integrated_lufs(&tone, 48_000);
        assert!(lufs > -12.0 && lufs < -2.0, "expected ~-6 LUFS, got {lufs}");
    }

    #[test]
    fn test_welch_passband_parity_metric_contract() {
        let mut prng = 0x55AA_1234_9E37_79B9_u64;
        let broadband: Vec<f32> = (0..4_096)
            .map(|_| {
                prng = prng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                ((((prng >> 33) as f64) / ((1_u64 << 31) as f64) - 1.0) * 0.25) as f32
            })
            .collect();

        // Exact self-parity must evaluate to 0.000 dB across 40 Hz..20 kHz.
        let self_db =
            compute_welch_passband_parity_db(&broadband, &broadband, &broadband, &broadband, false)
                .expect("self parity");
        assert!(self_db.abs() < 1.0e-12, "expected 0.000 dB, got {self_db}");

        // Pure wideband +2.5 dB gain offset must evaluate to exactly 2.500 dB.
        let gain_2p5 = 10.0_f64.powf(2.5 / 20.0) as f32;
        let scaled: Vec<f32> = broadband.iter().map(|&v| v * gain_2p5).collect();
        let gain_db =
            compute_welch_passband_parity_db(&scaled, &scaled, &broadband, &broadband, true)
                .expect("scaled parity");
        assert!(
            (gain_db - 2.5).abs() < 1.0e-4,
            "expected 2.500 dB, got {gain_db}"
        );

        // Silent and short buffers return 0.0 cleanly.
        assert_eq!(
            compute_welch_passband_parity_db(
                &[0.0; 512],
                &[0.0; 512],
                &[0.0; 512],
                &[0.0; 512],
                false
            )
            .expect("silent parity"),
            0.0
        );
        assert_eq!(
            compute_welch_passband_parity_db(
                &broadband[..32],
                &broadband[..32],
                &broadband[..32],
                &broadband[..32],
                false
            )
            .expect("short parity"),
            0.0
        );

        // Un-weakened REQ-5.5 (< 0.06 dB across 40 Hz..20 kHz) on active 4-cell strips across
        // BOTH L_2 and L_4 readouts and lin_mix in {0.0, 0.5, 1.0} (g_di_lr = [0.0, 0.0]) driven
        // by small-signal (-60 dBFS, 1e-3 peak) broadband white noise.
        let dry_lr: Vec<[f32; 2]> = broadband
            .iter()
            .map(|&s| [4.0e-3 * s, 4.0e-3 * s])
            .collect();
        for use_l4 in [false, true] {
            for lin_mix in [0.0_f64, 0.5, 1.0] {
                let mut model = SonaV5ModelF64::new(48_000.0);
                model.g_di_lr = [0.0, 0.0];
                dnam_train::set_strip_unity_passthrough(&mut model.strips[0]);
                for s_stage in &mut model.strips[0].stages_s {
                    s_stage.drive = [1.0; 4];
                    s_stage.lin_mix = [lin_mix; 4];
                }
                if use_l4 {
                    for ch in 0..2 {
                        let l2_ro = model.strips[0].w_ro_lr[ch];
                        model.strips[0].w_ro_lr[ch] = [0.0; 24];
                        model.strips[0].w_ro_lr[ch][12..24].copy_from_slice(&l2_ro[0..12]);
                    }
                } else {
                    model.t_dense_l[0] = 0.18;
                    model.t_dense_r[0] = 0.15;
                }
                let dbin = encode_v5_model_to_dnam_bin(&model, Tier::Ultra).expect("encode strip");
                let parity_db = measure_live_master_passband_parity_db(
                    &dbin,
                    Tier::Ultra,
                    &dry_lr,
                    false,
                    false,
                )
                .expect("active strip parity");
                assert!(
                    parity_db.is_finite() && parity_db < REQ_5_5_LIVE_MASTER_PARITY_MAX_DB,
                    "active 4-cell strip (l4={use_l4}, lin_mix={lin_mix}) Live/Master 40Hz..20kHz parity {parity_db:.4} dB >= {REQ_5_5_LIVE_MASTER_PARITY_MAX_DB} dB"
                );
            }
        }
    }

    #[test]
    fn test_welch_passband_parity_active_strip_atoms_under_0_06_db() {
        let mut prng = 0x55AA_1234_9E37_79B9_u64;
        let dry_1e3: Vec<[f32; 2]> = (0..4_096)
            .map(|_| {
                prng = prng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let s = ((((prng >> 33) as f64) / ((1_u64 << 31) as f64) - 1.0) * 1.0e-3) as f32;
                [s, s]
            })
            .collect();
        let dry_1e6: Vec<[f32; 2]> = dry_1e3
            .iter()
            .map(|lr| [lr[0] * 1.0e-3, lr[1] * 1.0e-3])
            .collect();

        let eval = |model: &SonaV5ModelF64, probe: &[[f32; 2]]| -> f64 {
            let dbin = encode_v5_model_to_dnam_bin(model, Tier::Ultra).expect("encode");
            measure_live_master_passband_parity_db(&dbin, Tier::Ultra, probe, true, false)
                .expect("parity")
        };

        // High cascaded drive (8^4 = +72 dB) in the linear small-signal regime (`1e-6` peak).
        let mut m_drv = SonaV5ModelF64::new(48_000.0);
        m_drv.g_di_lr = [0.0, 0.0];
        dnam_train::set_strip_unity_passthrough(&mut m_drv.strips[0]);
        for s in &mut m_drv.strips[0].stages_s {
            s.drive = [8.0; 4];
            s.lin_mix = [0.0; 4];
        }
        for ch in 0..2 {
            let l2 = m_drv.strips[0].w_ro_lr[ch];
            m_drv.strips[0].w_ro_lr[ch] = [0.0; 24];
            m_drv.strips[0].w_ro_lr[ch][12..24].copy_from_slice(&l2[0..12]);
        }
        let db_drv = eval(&m_drv, &dry_1e6);

        // Non-unity audio-band SVFs (720 Hz HPF + 2262 Hz LPF).
        let mut m_svf = SonaV5ModelF64::new(48_000.0);
        m_svf.g_di_lr = [0.0, 0.0];
        dnam_train::set_strip_unity_passthrough(&mut m_svf.strips[0]);
        m_svf.strips[0].stages_l[0].log2_fc_hz = [720.0_f64.log2(); 4];
        m_svf.strips[0].stages_l[0].c_u = [1.0; 4];
        m_svf.strips[0].stages_l[0].c_lp = [-1.0; 4];
        m_svf.strips[0].stages_l[0].c_bp = [-core::f64::consts::SQRT_2; 4];
        m_svf.strips[0].stages_l[1].log2_fc_hz = [2_262.0_f64.log2(); 4];
        m_svf.strips[0].stages_l[1].c_u = [0.0; 4];
        m_svf.strips[0].stages_l[1].c_lp = [1.0; 4];
        let db_svf = eval(&m_svf, &dry_1e3);

        // Active Atom D (envelope + VCA + dynamic bias) and Atom S (g_even + wavefolder).
        let mut m_dyn = SonaV5ModelF64::new(48_000.0);
        m_dyn.g_di_lr = [0.0, 0.0];
        dnam_train::set_strip_unity_passthrough(&mut m_dyn.strips[0]);
        m_dyn.strips[0].stages_d[0].tau_rel_inv_hz = [200.0; 4];
        m_dyn.strips[0].stages_d[0].beta_rect = [2.0; 4];
        m_dyn.strips[0].stages_d[0].vca_slope = [2.0; 4];
        m_dyn.strips[0].stages_d[0].b_dyn = [0.5; 4];
        let db_dyn = eval(&m_dyn, &dry_1e3);

        let mut m_s = SonaV5ModelF64::new(48_000.0);
        m_s.g_di_lr = [0.0, 0.0];
        dnam_train::set_strip_unity_passthrough(&mut m_s.strips[0]);
        for s in &mut m_s.strips[0].stages_s {
            s.drive = [1.0; 4];
            s.g_even = [0.5; 4];
            s.wf_mix = [0.5; 4];
            s.lin_mix = [0.0; 4];
        }
        let db_s = eval(&m_s, &dry_1e3);

        assert!(
            db_drv < REQ_5_5_LIVE_MASTER_PARITY_MAX_DB
                && db_svf < REQ_5_5_LIVE_MASTER_PARITY_MAX_DB
                && db_dyn < REQ_5_5_LIVE_MASTER_PARITY_MAX_DB
                && db_s < REQ_5_5_LIVE_MASTER_PARITY_MAX_DB,
            "active-strip atom parity must be < {REQ_5_5_LIVE_MASTER_PARITY_MAX_DB} dB: drv={db_drv:.4} dB, svf={db_svf:.4} dB, dyn={db_dyn:.4} dB, s={db_s:.4} dB"
        );
    }
}
