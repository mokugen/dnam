#![forbid(unsafe_code)]
//! Mode-matched (`RenderMode::Live` for `Lite`/`Full`, `RenderMode::Master` for `Pro`/`Ultra`)
//! cached UATT fast-cert evaluation across all four `SONA v5.0` tiers (`solver::stage_b_backbone::eval_cert`).

use dnam_engine::schema::DnamError;
use dnam_train::perceptual::{UattCertTargetCache, UattFastCertMetrics};
use dnam_vm::SonaVm;
use dnam_vm::Tier;
use dnam_vm::bin::DnamBinView;
use dnam_vm::math::DefaultMathBackend;

use super::{ALL_TIERS, map_stage_err};
use crate::metrics::TargetRepeatabilityProfile;
use crate::solver::canonical_eval_warmup;

/// Returns `true` when `tier` certifies in `RenderMode::Master` (`Pro` / `Ultra`, `PDC = 38/32/2`)
/// vs `RenderMode::Live` (`Lite` / `Full`, `PDC = 16/16/2`, `ADR-0030`, `REQ-5.5`).
#[inline]
#[must_use]
pub(crate) const fn is_master_certification_tier(tier: Tier) -> bool {
    matches!(tier, Tier::Pro | Tier::Ultra)
}

pub(super) fn resolve_mean_phase_coherence(
    rep_profiles: Option<[TargetRepeatabilityProfile; 2]>,
    mono_out: bool,
) -> f64 {
    let Some([p0, p1]) = rep_profiles else {
        return 0.95;
    };
    if mono_out {
        if p0.is_incoherent() {
            0.0
        } else {
            p0.phase_coherence.clamp(0.0, 1.0)
        }
    } else if p0.is_incoherent() || p1.is_incoherent() {
        0.0
    } else {
        p0.phase_coherence.min(p1.phase_coherence).clamp(0.0, 1.0)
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
    let offline_master = is_master_certification_tier(tier);
    let mut vm =
        SonaVm::<DefaultMathBackend>::from_view_owned(&view, tier, sr as f32, offline_master)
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
        return Ok(c.eval_fast_cert_cached(&mdl_l, &mdl_r).ok());
    }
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
    let Ok(mut local_cache) = UattCertTargetCache::new(&dry_mid, &tgt_l, &tgt_r, sr, 0.0) else {
        return Ok(None);
    };
    Ok(local_cache.eval_fast_cert_cached(&mdl_l, &mdl_r).ok())
}

pub(super) fn eval_all_four_tier_fast_cert_at_rate(
    dnam_bin: &[u8],
    mono_out: bool,
    dual_in: bool,
    dry_lr: &[[f32; 2]],
    wet_lr: &[[f32; 2]],
    sr_hz: f64,
) -> Result<[Option<UattFastCertMetrics>; 4], DnamError> {
    let n = dry_lr.len().min(wet_lr.len());
    let warmup = canonical_eval_warmup(n).min(n.saturating_sub(1));
    let keep_in_r = dual_in || !mono_out;
    let sr = if sr_hz.is_finite() && sr_hz >= 8_000.0 {
        sr_hz
    } else {
        48_000.0
    };
    let mut cache = if n > warmup + 8 {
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

    let mut out = [None, None, None, None];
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
        certs[i]
            .as_ref()
            .map_or(0.0_f32, |m| m.phase_lock_db as f32)
    }))
}
