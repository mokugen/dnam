#![forbid(unsafe_code)]
//! Cached UATT fast-cert evaluation across all four `SONA` tiers for Stage B backbone gating
//! and progress telemetry (`solver::stage_b_backbone::eval_cert`).

use dnam_engine::schema::DnamError;
use dnam_train::Pass3VarProOptions;
use dnam_train::perceptual::{UattCertTargetCache, UattFastCertMetrics};
use dnam_train::solver::pass3_varpro::PatchReadoutOptions;
use dnam_vm::SonaVm;
use dnam_vm::Tier;
use dnam_vm::bin::DnamBinView;
use dnam_vm::math::DefaultMathBackend;

use super::{ALL_TIERS, map_stage_err};
use crate::metrics::TargetRepeatabilityProfile;
use crate::solver::canonical_eval_warmup;

fn resolve_coherence_params(
    rep_profiles: Option<[TargetRepeatabilityProfile; 2]>,
    mono_out: bool,
) -> (f64, [bool; 3], f64) {
    let Some([p0, p1]) = rep_profiles else {
        return (1.0, [true; 3], 0.0);
    };
    if mono_out {
        let phase_coherence = if p0.is_incoherent() {
            0.0
        } else {
            p0.phase_coherence
        };
        return (phase_coherence, p0.reg_coherent, p0.effective_noise_sq());
    }
    let phase_coherence = if p0.is_incoherent() || p1.is_incoherent() {
        0.0
    } else {
        p0.phase_coherence.min(p1.phase_coherence)
    };
    let reg_coherent = [
        p0.reg_coherent[0] && p1.reg_coherent[0],
        p0.reg_coherent[1] && p1.reg_coherent[1],
        p0.reg_coherent[2] && p1.reg_coherent[2],
    ];
    let external_noise_sq = p0.effective_noise_sq().max(p1.effective_noise_sq());
    (phase_coherence, reg_coherent, external_noise_sq)
}

pub(super) fn pass3_varpro_options_from_profiles(
    rep_profiles: Option<[TargetRepeatabilityProfile; 2]>,
    mono_out: bool,
    skip_spectral_refine: bool,
) -> Pass3VarProOptions {
    let (phase_coherence, reg_coherent, external_noise_sq) =
        resolve_coherence_params(rep_profiles, mono_out);
    Pass3VarProOptions {
        skip_spectral_refine,
        phase_coherence,
        reg_coherent,
        external_noise_sq,
        ..Pass3VarProOptions::default()
    }
}

pub(super) fn patch_readout_options_from_profiles(
    rep_profiles: Option<[TargetRepeatabilityProfile; 2]>,
    mono_out: bool,
) -> PatchReadoutOptions {
    let (phase_coherence, reg_coherent, external_noise_sq) =
        resolve_coherence_params(rep_profiles, mono_out);
    PatchReadoutOptions {
        phase_coherence,
        reg_coherent,
        external_noise_sq,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_tier_fast_cert(
    dnam_bin: &[u8],
    tier: Tier,
    mono_out: bool,
    dual_in: bool,
    dry_lr: &[[f32; 2]],
    wet_lr: &[[f32; 2]],
    sr_hz: f64,
    cache: Option<&mut UattCertTargetCache>,
) -> Result<Option<UattFastCertMetrics>, DnamError> {
    let n = dry_lr.len().min(wet_lr.len());
    if n == 0 {
        return Ok(None);
    }
    let sr = if sr_hz.is_finite() && sr_hz >= 8_000.0 {
        sr_hz
    } else {
        48_000.0
    };
    let view = DnamBinView::parse(dnam_bin).map_err(map_stage_err)?;
    let mut vm = SonaVm::<DefaultMathBackend>::from_view_owned(&view, tier, sr as f32, false)
        .map_err(map_stage_err)?;
    let lat = vm.get_latency_samples();
    let keep_in_r = dual_in || !mono_out;
    let mut in_l: Vec<f32> = Vec::with_capacity(n + lat);
    in_l.extend(dry_lr[..n].iter().map(|lr| lr[0]));
    in_l.resize(n + lat, 0.0);
    let mut in_r: Vec<f32> = Vec::with_capacity(n + lat);
    in_r.extend(
        dry_lr[..n]
            .iter()
            .map(|lr| if keep_in_r { lr[1] } else { lr[0] }),
    );
    in_r.resize(n + lat, 0.0);
    let (mut out_l, mut out_r) = (vec![0.0_f32; n + lat], vec![0.0_f32; n + lat]);
    vm.process_block(&in_l, &in_r, &mut out_l, &mut out_r)
        .map_err(map_stage_err)?;

    let warmup = canonical_eval_warmup(n).min(n.saturating_sub(1));
    if n <= warmup + 8 {
        return Ok(None);
    }
    let tgt_e: f64 = wet_lr[warmup..n]
        .iter()
        .map(|lr| {
            let l = f64::from(lr[0]);
            if mono_out {
                l * l
            } else {
                let r = f64::from(lr[1]);
                l * l + r * r
            }
        })
        .sum();
    if tgt_e <= 1.0e-18 {
        let out_e: f64 = out_l[lat + warmup..lat + n]
            .iter()
            .zip(&out_r[lat + warmup..lat + n])
            .map(|(&ol, &or)| {
                let l = f64::from(ol);
                if mono_out {
                    l * l
                } else {
                    let r = f64::from(or);
                    l * l + r * r
                }
            })
            .sum();
        let pl = if out_e <= 1.0e-18 { -120.0 } else { 0.0 };
        return Ok(Some(UattFastCertMetrics {
            tone_ltas_db: 0.0,
            dyn_env_db: 0.0,
            phase_lock_db: pl,
            macro_phase_lock_db: [pl; 3],
            model_erb_power: [0.0; 36],
            target_erb_power: [0.0; 36],
        }));
    }
    let mdl_l: Vec<f64> = out_l[lat + warmup..lat + n]
        .iter()
        .copied()
        .map(f64::from)
        .collect();
    let mdl_r: Vec<f64> = if mono_out {
        mdl_l.clone()
    } else {
        out_r[lat + warmup..lat + n]
            .iter()
            .copied()
            .map(f64::from)
            .collect()
    };
    if let Some(c) = cache {
        let fast = c
            .eval_fast_cert_cached(&mdl_l, &mdl_r)
            .map_err(map_stage_err)?;
        return Ok(Some(fast));
    }
    let dry_mid: Vec<f64> = in_l[warmup..n]
        .iter()
        .zip(&in_r[warmup..n])
        .map(|(&l, &r)| 0.5 * (f64::from(l) + f64::from(r)))
        .collect();
    let tgt_l: Vec<f64> = wet_lr[warmup..n]
        .iter()
        .map(|lr| f64::from(lr[0]))
        .collect();
    let tgt_r: Vec<f64> = wet_lr[warmup..n]
        .iter()
        .map(|lr| f64::from(if mono_out { lr[0] } else { lr[1] }))
        .collect();
    let mut local =
        UattCertTargetCache::new(&dry_mid, &tgt_l, &tgt_r, sr, 0.0).map_err(map_stage_err)?;
    let fast = local
        .eval_fast_cert_cached(&mdl_l, &mdl_r)
        .map_err(map_stage_err)?;
    Ok(Some(fast))
}

#[cfg(test)]
pub(super) fn eval_tier_phase_lock_db(
    dnam_bin: &[u8],
    tier: Tier,
    mono_out: bool,
    dual_in: bool,
    dry_lr: &[[f32; 2]],
    wet_lr: &[[f32; 2]],
) -> Result<f32, DnamError> {
    Ok(eval_tier_fast_cert(
        dnam_bin, tier, mono_out, dual_in, dry_lr, wet_lr, 48_000.0, None,
    )?
    .map_or(0.0, |m| m.phase_lock_db as f32))
}

#[cfg(test)]
pub(super) fn eval_all_four_tier_fast_cert(
    dnam_bin: &[u8],
    mono_out: bool,
    dual_in: bool,
    dry_lr: &[[f32; 2]],
    wet_lr: &[[f32; 2]],
) -> Result<[Option<UattFastCertMetrics>; 4], DnamError> {
    eval_all_four_tier_fast_cert_at_rate(dnam_bin, mono_out, dual_in, dry_lr, wet_lr, 48_000.0)
}

pub(super) fn eval_all_four_tier_fast_cert_at_rate(
    dnam_bin: &[u8],
    mono_out: bool,
    dual_in: bool,
    dry_lr: &[[f32; 2]],
    wet_lr: &[[f32; 2]],
    sr_hz: f64,
) -> Result<[Option<UattFastCertMetrics>; 4], DnamError> {
    let sr = if sr_hz.is_finite() && sr_hz >= 8_000.0 {
        sr_hz
    } else {
        48_000.0
    };
    let n = dry_lr.len().min(wet_lr.len());
    let warmup = canonical_eval_warmup(n).min(n.saturating_sub(1));
    let cache = if n > warmup + 8 {
        let keep_in_r = dual_in || !mono_out;
        let dry_mid: Vec<f64> = dry_lr[warmup..n]
            .iter()
            .map(|lr| 0.5 * (f64::from(lr[0]) + f64::from(if keep_in_r { lr[1] } else { lr[0] })))
            .collect();
        let tgt_l: Vec<f64> = wet_lr[warmup..n]
            .iter()
            .map(|lr| f64::from(lr[0]))
            .collect();
        let tgt_r: Vec<f64> = wet_lr[warmup..n]
            .iter()
            .map(|lr| f64::from(if mono_out { lr[0] } else { lr[1] }))
            .collect();
        UattCertTargetCache::new(&dry_mid, &tgt_l, &tgt_r, sr, 0.0).ok()
    } else {
        None
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        let eval_tier = |tier: Tier| -> Result<Option<UattFastCertMetrics>, DnamError> {
            let mut local_cache = cache.clone();
            eval_tier_fast_cert(
                dnam_bin,
                tier,
                mono_out,
                dual_in,
                dry_lr,
                wet_lr,
                sr,
                local_cache.as_mut(),
            )
        };
        let results: [Result<Option<UattFastCertMetrics>, DnamError>; 4] =
            std::thread::scope(|s| {
                let h0 = s.spawn(|| eval_tier(ALL_TIERS[0]));
                let h1 = s.spawn(|| eval_tier(ALL_TIERS[1]));
                let h2 = s.spawn(|| eval_tier(ALL_TIERS[2]));
                let r3 = eval_tier(ALL_TIERS[3]);
                let map_panic =
                    |_| DnamError::SchemaValidationError("eval_cert tier worker panicked".into());
                [
                    h0.join().unwrap_or_else(|e| Err(map_panic(e))),
                    h1.join().unwrap_or_else(|e| Err(map_panic(e))),
                    h2.join().unwrap_or_else(|e| Err(map_panic(e))),
                    r3,
                ]
            });
        let [r0, r1, r2, r3] = results;
        Ok([r0?, r1?, r2?, r3?])
    }

    #[cfg(target_arch = "wasm32")]
    {
        let mut cache = cache;
        let mut out: [Option<UattFastCertMetrics>; 4] = [None, None, None, None];
        for (idx, &tier) in ALL_TIERS.iter().enumerate() {
            out[idx] = eval_tier_fast_cert(
                dnam_bin,
                tier,
                mono_out,
                dual_in,
                dry_lr,
                wet_lr,
                sr,
                cache.as_mut(),
            )?;
        }
        Ok(out)
    }
}

pub(super) fn eval_all_four_tier_phase_lock_db_at_rate(
    dnam_bin: &[u8],
    mono_out: bool,
    dual_in: bool,
    dry_lr: &[[f32; 2]],
    wet_lr: &[[f32; 2]],
    sr_hz: f64,
) -> Result<[f32; 4], DnamError> {
    let certs =
        eval_all_four_tier_fast_cert_at_rate(dnam_bin, mono_out, dual_in, dry_lr, wet_lr, sr_hz)?;
    Ok(core::array::from_fn(|i| {
        certs[i].as_ref().map_or(0.0, |m| m.phase_lock_db as f32)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dnam_train::{Pass5EmitConfig, SonaModelF64, encode_model_to_dnam_bin};
    use std::f64::consts::TAU;

    #[test]
    fn test_eval_tier_phase_lock_db_mono_uses_live_2x_without_bounce_delay() {
        let mut model = SonaModelF64::new(48_000.0);
        model.active_fir_taps = Tier::Ultra.early_fir_taps();
        model.pre_conv_u_gain = [1.0, 1.0];
        model.direct_s2_u_gain = [0.0, 0.0];
        model.tank_dry_mix = 1.0;
        model.fir_l[0] = 0.5;
        model.fir_l[1] = -0.25;
        model.fir_r = model.fir_l;
        let bin = encode_model_to_dnam_bin(
            &model,
            Pass5EmitConfig {
                stereo_out: false,
                single_input: true,
                calibrate_lufs_trims: false,
                ..Pass5EmitConfig::default()
            },
        )
        .expect("mono 1x model encodes");

        let centers: Vec<f64> = dnam_train::losses::canonical_ltas_33_centers_hz()
            .iter()
            .copied()
            .filter(|&hz| (500.0..=8_000.0).contains(&hz))
            .collect();
        let n = 1_024_usize;
        let dry: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let t = (i as f64) / 48_000.0;
                let s: f64 = centers
                    .iter()
                    .enumerate()
                    .map(|(k, &hz)| (TAU * hz * t + 0.13 * (k as f64)).sin())
                    .sum();
                let x = (0.04 * s) as f32;
                [x, 0.0]
            })
            .collect();
        let wet: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let x0 = dry[i][0];
                let x1 = if i > 0 { dry[i - 1][0] } else { 0.0 };
                let y = 0.5 * x0 - 0.25 * x1;
                [y, y]
            })
            .collect();

        for tier in ALL_TIERS {
            let phase_lock = eval_tier_phase_lock_db(&bin, tier, true, false, &dry, &wet).unwrap();
            assert!(
                phase_lock < -38.0,
                "mono 1->1 eval_tier_phase_lock_db on {tier:?} must match Live 2x HB-FIR response without 4x bounce delay (got {phase_lock:.2} dB)"
            );
        }
    }

    #[test]
    fn test_incoherent_repeatability_profile_preserves_pass2_readouts_in_stage_b() {
        use super::super::{StageBSolveConfig, solve_stage_b_backbone_with_progress};
        use crate::proj::schema::DnamProjManifest;
        use crate::proj::vault::initialize_backbone_dnam_bin_if_needed;
        use crate::solver::progress::TrainerProgressHandle;
        use crate::solver::{ComputeBackendPreference, SolverQualityMode};
        use dnam_train::{
            StereoTrainingPairs, TrainRunner, decode_dnam_bin_to_model,
            run_pass3_varpro_readout_with_options,
        };

        let mut coh_partial = TargetRepeatabilityProfile::deterministic();
        coh_partial.phase_coherence = 0.65;
        coh_partial.noise_rms = 2.0e-3;
        let coh_opts =
            pass3_varpro_options_from_profiles(Some([coh_partial, coh_partial]), false, false);
        assert_eq!(coh_opts.phase_coherence, 0.65);
        assert_eq!(coh_opts.reg_coherent, [true, true, true]);
        assert!((coh_opts.external_noise_sq - 4.0e-6).abs() < 1.0e-18);

        let mut incoh = TargetRepeatabilityProfile::deterministic();
        incoh.phase_coherence = 0.08;
        incoh.reg_coherent = [true, false, true];
        incoh.noise_rms = 1.0e-3;
        let pass3_opts = pass3_varpro_options_from_profiles(Some([incoh, incoh]), false, false);
        assert_eq!(pass3_opts.phase_coherence, 0.0);
        assert_eq!(pass3_opts.reg_coherent, [true, false, true]);
        assert!((pass3_opts.external_noise_sq - 1.0e-6).abs() < 1.0e-18);

        let mut model = SonaModelF64::new(48_000.0);
        model.active_fir_taps = Tier::Ultra.early_fir_taps();
        model.pre_conv_u_gain = [0.65, 0.55];
        model.direct_s2_u_gain = [0.22, -0.17];
        model.w_ro[0][0] = 0.31;
        model.w_ro[0][6] = -0.19;
        model.fir_l[0] = 0.42;
        model.fir_r[0] = 0.37;
        model.ro_pole_48k = 0.015;
        let saved_w_ro = model.w_ro;
        let saved_fir_l = model.fir_l;
        let saved_fir_r = model.fir_r;
        let saved_pole = model.ro_pole_48k;

        let n = 1_024_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|i| 0.25 * (TAU * 220.0 * (i as f64) / 48_000.0).sin())
            .collect();
        let in_r = in_l.clone();
        let tgt_l: Vec<f64> = (0..n)
            .map(|i| {
                let lfo = 0.5 * (1.0 + (TAU * 3.1 * (i as f64) / 48_000.0).sin());
                lfo * in_l[i]
            })
            .collect();
        let tgt_r = tgt_l.clone();
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };
        let _rep = run_pass3_varpro_readout_with_options(
            &TrainRunner::cpu(),
            &mut model,
            &pairs,
            64,
            pass3_opts,
        )
        .expect("incoherent pass3 preserves pass2 readouts");
        assert_eq!(model.w_ro, saved_w_ro);
        assert_eq!(model.fir_l, saved_fir_l);
        assert_eq!(model.fir_r, saved_fir_r);
        assert_eq!(model.ro_pole_48k, saved_pole);

        // Full stage_b_backbone preserve_existing_backbone path forwards rep_profiles cleanly.
        let mut dnam_bin = initialize_backbone_dnam_bin_if_needed(None).expect("init dbin");
        let mut seed_model = decode_dnam_bin_to_model(&dnam_bin).expect("decode seed");
        seed_model.core_quads[0].adaa_drive[0] = 0.55;
        seed_model.w_ro = saved_w_ro;
        seed_model.fir_l = saved_fir_l;
        seed_model.fir_r = saved_fir_r;
        seed_model.pre_conv_u_gain = [0.65, 0.55];
        seed_model.direct_s2_u_gain = [0.22, -0.17];
        seed_model.ro_pole_48k = saved_pole;
        dnam_bin =
            encode_model_to_dnam_bin(&seed_model, Pass5EmitConfig::default()).expect("encode");
        let before_roundtrip = decode_dnam_bin_to_model(&dnam_bin).expect("decode before");

        let dry_lr: Vec<[f32; 2]> = in_l.iter().map(|&v| [v as f32, v as f32]).collect();
        let wet_lr: Vec<[f32; 2]> = tgt_l.iter().map(|&v| [v as f32, v as f32]).collect();
        let mut incoh_flag = TargetRepeatabilityProfile::deterministic();
        incoh_flag.has_diffuse_tail = true;
        incoh_flag.phase_coherence = 0.0;
        let _out = solve_stage_b_backbone_with_progress(
            &DnamProjManifest::default_reference(),
            &mut dnam_bin,
            &dry_lr,
            &wet_lr,
            n,
            StageBSolveConfig {
                gram_frame_stride: 4,
                preserve_existing_backbone: true,
                quality_mode: SolverQualityMode::ThresholdStop {
                    target_slack_milli_db: 0,
                    max_polish_iters: 1,
                },
                backend_preference: ComputeBackendPreference::Cpu,
                rep_profiles: Some([incoh_flag, TargetRepeatabilityProfile::deterministic()]),
                spectral_control_pivot_hz: None,
                finalize_pass5: false,
            },
            &TrainerProgressHandle::default(),
        )
        .expect("stage_b preserve incoherent succeeds");
        let after = decode_dnam_bin_to_model(&dnam_bin).expect("decode after");
        assert_eq!(after.w_ro, before_roundtrip.w_ro);
        assert_eq!(after.fir_l, before_roundtrip.fir_l);
        assert_eq!(after.fir_r, before_roundtrip.fir_r);
        assert_eq!(after.ro_pole_48k, before_roundtrip.ro_pole_48k);
    }
}
