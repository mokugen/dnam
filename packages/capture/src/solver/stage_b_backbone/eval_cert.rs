#![forbid(unsafe_code)]
//! Cached UATT fast-cert evaluation across all four `SONA` tiers for Stage B backbone gating
//! and progress telemetry (`solver::stage_b_backbone::eval_cert`).

use dnam_engine::schema::DnamError;
use dnam_train::perceptual::{UattCertTargetCache, UattFastCertMetrics};
use dnam_vm::SonaVm;
use dnam_vm::Tier;
use dnam_vm::bin::DnamBinView;
use dnam_vm::math::DefaultMathBackend;

use super::{ALL_TIERS, map_stage_err};
use crate::solver::canonical_besr_warmup;

pub(super) fn eval_tier_fast_cert(
    dnam_bin: &[u8],
    tier: Tier,
    mono_out: bool,
    dual_in: bool,
    dry_lr: &[[f32; 2]],
    wet_lr: &[[f32; 2]],
    cache: Option<&mut UattCertTargetCache>,
) -> Result<Option<UattFastCertMetrics>, DnamError> {
    let n = dry_lr.len().min(wet_lr.len());
    if n == 0 {
        return Ok(None);
    }
    let view = DnamBinView::parse(dnam_bin).map_err(map_stage_err)?;
    let mut vm = SonaVm::<DefaultMathBackend>::from_view_owned(&view, tier, 48_000.0, false)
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

    let warmup = canonical_besr_warmup(n).min(n.saturating_sub(1));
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
        UattCertTargetCache::new(&dry_mid, &tgt_l, &tgt_r, 48_000.0, 0.0).map_err(map_stage_err)?;
    let fast = local
        .eval_fast_cert_cached(&mdl_l, &mdl_r)
        .map_err(map_stage_err)?;
    Ok(Some(fast))
}

#[cfg(test)]
pub(super) fn eval_tier_esr_db(
    dnam_bin: &[u8],
    tier: Tier,
    mono_out: bool,
    dual_in: bool,
    dry_lr: &[[f32; 2]],
    wet_lr: &[[f32; 2]],
) -> Result<f32, DnamError> {
    Ok(
        eval_tier_fast_cert(dnam_bin, tier, mono_out, dual_in, dry_lr, wet_lr, None)?
            .map_or(0.0, |m| m.phase_lock_db as f32),
    )
}

pub(super) fn eval_all_four_tier_fast_cert(
    dnam_bin: &[u8],
    mono_out: bool,
    dual_in: bool,
    dry_lr: &[[f32; 2]],
    wet_lr: &[[f32; 2]],
) -> Result<[Option<UattFastCertMetrics>; 4], DnamError> {
    let n = dry_lr.len().min(wet_lr.len());
    let warmup = canonical_besr_warmup(n).min(n.saturating_sub(1));
    let mut cache = if n > warmup + 8 {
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
        UattCertTargetCache::new(&dry_mid, &tgt_l, &tgt_r, 48_000.0, 0.0).ok()
    } else {
        None
    };
    let mut out: [Option<UattFastCertMetrics>; 4] = [None, None, None, None];
    for (idx, &tier) in ALL_TIERS.iter().enumerate() {
        out[idx] = eval_tier_fast_cert(
            dnam_bin,
            tier,
            mono_out,
            dual_in,
            dry_lr,
            wet_lr,
            cache.as_mut(),
        )?;
    }
    Ok(out)
}

pub(super) fn eval_all_four_tier_esr_db(
    dnam_bin: &[u8],
    mono_out: bool,
    dual_in: bool,
    dry_lr: &[[f32; 2]],
    wet_lr: &[[f32; 2]],
) -> Result<[f32; 4], DnamError> {
    let certs = eval_all_four_tier_fast_cert(dnam_bin, mono_out, dual_in, dry_lr, wet_lr)?;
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
    fn test_eval_tier_esr_db_mono_uses_live_1x_without_bounce_delay() {
        let mut model = SonaModelF64::new(48_000.0);
        model.oversample_upper_tiers_2x = false;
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
            let esr = eval_tier_esr_db(&bin, tier, true, false, &dry, &wet).unwrap();
            assert!(
                esr < -38.0,
                "mono 1->1 eval_tier_esr_db on {tier:?} must match Live 2x HB-FIR response without 4x bounce delay (got {esr:.2} dB)"
            );
        }
    }
}
