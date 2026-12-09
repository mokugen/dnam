#![forbid(unsafe_code)]
//! Deterministic L/R readout symmetry enforcement and mono-summed LUFS trim recalibration for
//! single-input mono-output captures (`manifest.base.io_config.output_mode == "mono"`,
//! `inputs < 2`), preventing coherent `0.5 * (L + R)` cancellation when `Pass 5` or preserved
//! anchors introduce slight left/right readout asymmetry (`REQ-5.4`).

use dnam_engine::schema::DnamError;
use dnam_kernels::SONA_V4_TILE_COUNTS;
use dnam_train::perceptual::UattCertTargetCache;
use dnam_train::{
    Pass5EmitConfig, SonaModelF64, TierReadoutPrefixF64, compute_itu_bs1770_lufs,
    decode_dnam_bin_to_model, encode_model_to_dnam_bin,
};
use dnam_vm::math::DefaultMathBackend;
use dnam_vm::{SonaVm, Tier};

use super::ALL_TIERS;

const MONO_SYMMETRY_MAX_DIFF: f64 = 1.0e-5;
const MONO_LUFS_DRIFT_MAX_LU: f64 = 0.02;
const COLLAPSED_TIER_EQ_TOL: f64 = 1.0e-7;

fn tier_delta_blocks_zero(model: &SonaModelF64, ti: usize) -> bool {
    if !(1..4).contains(&ti) {
        return false;
    }
    let tile_start = SONA_V4_TILE_COUNTS[ti - 1];
    let tile_end = SONA_V4_TILE_COUNTS[ti];
    if model.tiles[tile_start..tile_end]
        .iter()
        .any(|tile| *tile != Default::default())
    {
        return false;
    }
    let tq = &model.transport_quads[ti];
    !(tq.input_gains
        .iter()
        .any(|&v| v.abs() > COLLAPSED_TIER_EQ_TOL)
        || tq
            .wet_tap_l
            .iter()
            .any(|&v| v.abs() > COLLAPSED_TIER_EQ_TOL)
        || tq
            .wet_tap_r
            .iter()
            .any(|&v| v.abs() > COLLAPSED_TIER_EQ_TOL))
}

fn prefix_slot_eq(
    model: &SonaModelF64,
    lhs: Option<&TierReadoutPrefixF64>,
    rhs: Option<&TierReadoutPrefixF64>,
    lanes: usize,
    fir_taps: usize,
    kautz_pairs: usize,
) -> bool {
    let pair_eq = |a: [f64; 2], b: [f64; 2]| {
        (a[0] - b[0]).abs() <= COLLAPSED_TIER_EQ_TOL && (a[1] - b[1]).abs() <= COLLAPSED_TIER_EQ_TOL
    };
    let lhs_pre_u = lhs.map_or(model.pre_conv_u_gain, |p| p.pre_conv_u_gain);
    let rhs_pre_u = rhs.map_or(model.pre_conv_u_gain, |p| p.pre_conv_u_gain);
    let lhs_pre_hp = lhs.map_or(model.pre_conv_hp_gain, |p| p.pre_conv_hp_gain);
    let rhs_pre_hp = rhs.map_or(model.pre_conv_hp_gain, |p| p.pre_conv_hp_gain);
    let lhs_dir_u = lhs.map_or(model.direct_s2_u_gain, |p| p.direct_s2_u_gain);
    let rhs_dir_u = rhs.map_or(model.direct_s2_u_gain, |p| p.direct_s2_u_gain);
    let lhs_dir_hp = lhs.map_or(model.direct_s2_hp_gain, |p| p.direct_s2_hp_gain);
    let rhs_dir_hp = rhs.map_or(model.direct_s2_hp_gain, |p| p.direct_s2_hp_gain);
    if !pair_eq(lhs_pre_u, rhs_pre_u)
        || !pair_eq(lhs_pre_hp, rhs_pre_hp)
        || !pair_eq(lhs_dir_u, rhs_dir_u)
        || !pair_eq(lhs_dir_hp, rhs_dir_hp)
    {
        return false;
    }

    let lhs_w = lhs.map_or(&model.w_ro, |p| &p.w_ro);
    let rhs_w = rhs.map_or(&model.w_ro, |p| &p.w_ro);
    if lhs_w[..lanes].iter().zip(&rhs_w[..lanes]).any(|(a, b)| {
        a.iter()
            .zip(b)
            .any(|(&x, &y)| (x - y).abs() > COLLAPSED_TIER_EQ_TOL)
    }) {
        return false;
    }

    let lhs_fl = lhs.map_or(&model.fir_l, |p| &p.fir_l);
    let rhs_fl = rhs.map_or(&model.fir_l, |p| &p.fir_l);
    let lhs_fr = lhs.map_or(&model.fir_r, |p| &p.fir_r);
    let rhs_fr = rhs.map_or(&model.fir_r, |p| &p.fir_r);
    if lhs_fl[..fir_taps]
        .iter()
        .zip(&rhs_fl[..fir_taps])
        .any(|(&x, &y)| (x - y).abs() > COLLAPSED_TIER_EQ_TOL)
        || lhs_fr[..fir_taps]
            .iter()
            .zip(&rhs_fr[..fir_taps])
            .any(|(&x, &y)| (x - y).abs() > COLLAPSED_TIER_EQ_TOL)
    {
        return false;
    }

    for k in 0..kautz_pairs {
        let (l_bg, l_cl, l_cil, l_cr, l_cir) = lhs.map_or_else(
            || {
                let kz = &model.kautz[k];
                (kz.b_gamma, kz.c_re_l, kz.c_im_l, kz.c_re_r, kz.c_im_r)
            },
            |p| {
                (
                    p.kautz_b_gamma[k],
                    p.kautz_c_re_l[k],
                    p.kautz_c_im_l[k],
                    p.kautz_c_re_r[k],
                    p.kautz_c_im_r[k],
                )
            },
        );
        let (r_bg, r_cl, r_cil, r_cr, r_cir) = rhs.map_or_else(
            || {
                let kz = &model.kautz[k];
                (kz.b_gamma, kz.c_re_l, kz.c_im_l, kz.c_re_r, kz.c_im_r)
            },
            |p| {
                (
                    p.kautz_b_gamma[k],
                    p.kautz_c_re_l[k],
                    p.kautz_c_im_l[k],
                    p.kautz_c_re_r[k],
                    p.kautz_c_im_r[k],
                )
            },
        );
        if (l_bg - r_bg).abs() > COLLAPSED_TIER_EQ_TOL
            || (l_cl - r_cl).abs() > COLLAPSED_TIER_EQ_TOL
            || (l_cil - r_cil).abs() > COLLAPSED_TIER_EQ_TOL
            || (l_cr - r_cr).abs() > COLLAPSED_TIER_EQ_TOL
            || (l_cir - r_cir).abs() > COLLAPSED_TIER_EQ_TOL
        {
            return false;
        }
    }
    true
}

fn tier_is_collapsed_to_prev(model: &SonaModelF64, ti: usize) -> bool {
    if !(1..4).contains(&ti) || !tier_delta_blocks_zero(model, ti) {
        return false;
    }
    let prev = ALL_TIERS[ti - 1];
    let cur = ALL_TIERS[ti];
    let prev_lanes = prev.channels();
    let cur_lanes = cur.channels();
    let prev_firs = prev.early_fir_taps();
    let cur_firs = cur.early_fir_taps();
    let prev_kautz = prev.kautz_pairs();
    let cur_kautz = cur.kautz_pairs();

    let prev_ov = model.tier_overrides[ti - 1].as_deref();
    let cur_ov = model.tier_overrides[ti].as_deref();

    let cur_w = cur_ov.map_or(&model.w_ro, |p| &p.w_ro);
    let cur_fl = cur_ov.map_or(&model.fir_l, |p| &p.fir_l);
    let cur_fr = cur_ov.map_or(&model.fir_r, |p| &p.fir_r);
    if cur_w[prev_lanes..cur_lanes]
        .iter()
        .any(|row| row.iter().any(|&v| v.abs() > COLLAPSED_TIER_EQ_TOL))
        || cur_fl[prev_firs..cur_firs]
            .iter()
            .any(|&v| v.abs() > COLLAPSED_TIER_EQ_TOL)
        || cur_fr[prev_firs..cur_firs]
            .iter()
            .any(|&v| v.abs() > COLLAPSED_TIER_EQ_TOL)
    {
        return false;
    }
    for k in prev_kautz..cur_kautz {
        let (cl, cil, cr, cir) = cur_ov.map_or_else(
            || {
                let kz = &model.kautz[k];
                (kz.c_re_l, kz.c_im_l, kz.c_re_r, kz.c_im_r)
            },
            |p| {
                (
                    p.kautz_c_re_l[k],
                    p.kautz_c_im_l[k],
                    p.kautz_c_re_r[k],
                    p.kautz_c_im_r[k],
                )
            },
        );
        if cl.abs() > COLLAPSED_TIER_EQ_TOL
            || cil.abs() > COLLAPSED_TIER_EQ_TOL
            || cr.abs() > COLLAPSED_TIER_EQ_TOL
            || cir.abs() > COLLAPSED_TIER_EQ_TOL
        {
            return false;
        }
    }

    if !model.prefix_override_needed[ti] && cur_ov.is_none() && prev_ov.is_none() {
        return true;
    }
    prefix_slot_eq(model, prev_ov, cur_ov, prev_lanes, prev_firs, prev_kautz)
}

fn sync_collapsed_tier_gain_trims(model: &mut SonaModelF64, collapsed_to_prev: [bool; 4]) {
    for ti in (0..3).rev() {
        if (ti + 1..4).all(|k| collapsed_to_prev[k]) {
            model.tier_gain_trim[ti] = model.tier_gain_trim[3];
        }
    }
    for ti in 1..4 {
        if collapsed_to_prev[ti] && !(ti + 1..4).all(|k| collapsed_to_prev[k]) {
            model.tier_gain_trim[ti] = model.tier_gain_trim[ti - 1];
        }
    }
}

fn symmetrize_w_ro_rows(w_ro: &mut [[f64; 12]; 40]) {
    for row in w_ro.iter_mut() {
        for pair in 0..6 {
            let l = row[2 * pair];
            let r = row[2 * pair + 1];
            let avg = 0.5 * (l + r);
            row[2 * pair] = avg;
            row[2 * pair + 1] = avg;
        }
    }
}

fn symmetrize_prefix(pfx: &mut TierReadoutPrefixF64) {
    let pc = 0.5 * (pfx.pre_conv_u_gain[0] + pfx.pre_conv_u_gain[1]);
    pfx.pre_conv_u_gain = [pc, pc];
    let pchp = 0.5 * (pfx.pre_conv_hp_gain[0] + pfx.pre_conv_hp_gain[1]);
    pfx.pre_conv_hp_gain = [pchp, pchp];
    let ds = 0.5 * (pfx.direct_s2_u_gain[0] + pfx.direct_s2_u_gain[1]);
    pfx.direct_s2_u_gain = [ds, ds];
    let dshp = 0.5 * (pfx.direct_s2_hp_gain[0] + pfx.direct_s2_hp_gain[1]);
    pfx.direct_s2_hp_gain = [dshp, dshp];
    symmetrize_w_ro_rows(&mut pfx.w_ro);
    for k in 0..pfx.fir_l.len() {
        let v = 0.5 * (pfx.fir_l[k] + pfx.fir_r[k]);
        pfx.fir_l[k] = v;
        pfx.fir_r[k] = v;
    }
    for k in 0..pfx.kautz_c_re_l.len() {
        let re = 0.5 * (pfx.kautz_c_re_l[k] + pfx.kautz_c_re_r[k]);
        let im = 0.5 * (pfx.kautz_c_im_l[k] + pfx.kautz_c_im_r[k]);
        pfx.kautz_c_re_l[k] = re;
        pfx.kautz_c_re_r[k] = re;
        pfx.kautz_c_im_l[k] = im;
        pfx.kautz_c_im_r[k] = im;
    }
}

fn model_has_lr_asymmetry(model: &SonaModelF64) -> bool {
    let check_base = (model.pre_conv_u_gain[0] - model.pre_conv_u_gain[1]).abs()
        > MONO_SYMMETRY_MAX_DIFF
        || (model.pre_conv_hp_gain[0] - model.pre_conv_hp_gain[1]).abs() > MONO_SYMMETRY_MAX_DIFF
        || (model.direct_s2_u_gain[0] - model.direct_s2_u_gain[1]).abs() > MONO_SYMMETRY_MAX_DIFF
        || (model.direct_s2_hp_gain[0] - model.direct_s2_hp_gain[1]).abs() > MONO_SYMMETRY_MAX_DIFF
        || model
            .w_ro
            .iter()
            .any(|r| (0..6).any(|p| (r[2 * p] - r[2 * p + 1]).abs() > MONO_SYMMETRY_MAX_DIFF))
        || model
            .fir_l
            .iter()
            .zip(&model.fir_r)
            .any(|(l, r)| (l - r).abs() > MONO_SYMMETRY_MAX_DIFF)
        || model.kautz.iter().any(|k| {
            (k.c_re_l - k.c_re_r).abs() > MONO_SYMMETRY_MAX_DIFF
                || (k.c_im_l - k.c_im_r).abs() > MONO_SYMMETRY_MAX_DIFF
        })
        || model.transport_quads.iter().any(|tq| {
            tq.wet_tap_l
                .iter()
                .zip(&tq.wet_tap_r)
                .any(|(l, r)| (l - r).abs() > MONO_SYMMETRY_MAX_DIFF)
        });
    if check_base {
        return true;
    }
    model.tier_overrides.iter().flatten().any(|ov| {
        (ov.pre_conv_u_gain[0] - ov.pre_conv_u_gain[1]).abs() > MONO_SYMMETRY_MAX_DIFF
            || (ov.pre_conv_hp_gain[0] - ov.pre_conv_hp_gain[1]).abs() > MONO_SYMMETRY_MAX_DIFF
            || (ov.direct_s2_u_gain[0] - ov.direct_s2_u_gain[1]).abs() > MONO_SYMMETRY_MAX_DIFF
            || (ov.direct_s2_hp_gain[0] - ov.direct_s2_hp_gain[1]).abs() > MONO_SYMMETRY_MAX_DIFF
            || ov
                .w_ro
                .iter()
                .any(|r| (0..6).any(|p| (r[2 * p] - r[2 * p + 1]).abs() > MONO_SYMMETRY_MAX_DIFF))
            || ov
                .fir_l
                .iter()
                .zip(&ov.fir_r)
                .any(|(l, r)| (l - r).abs() > MONO_SYMMETRY_MAX_DIFF)
            || ov
                .kautz_c_re_l
                .iter()
                .zip(&ov.kautz_c_re_r)
                .any(|(l, r)| (l - r).abs() > MONO_SYMMETRY_MAX_DIFF)
            || ov
                .kautz_c_im_l
                .iter()
                .zip(&ov.kautz_c_im_r)
                .any(|(l, r)| (l - r).abs() > MONO_SYMMETRY_MAX_DIFF)
    })
}

pub(super) fn symmetrize_mono_model_readouts(model: &mut SonaModelF64) {
    let pc = 0.5 * (model.pre_conv_u_gain[0] + model.pre_conv_u_gain[1]);
    model.pre_conv_u_gain = [pc, pc];
    let pchp = 0.5 * (model.pre_conv_hp_gain[0] + model.pre_conv_hp_gain[1]);
    model.pre_conv_hp_gain = [pchp, pchp];
    let ds = 0.5 * (model.direct_s2_u_gain[0] + model.direct_s2_u_gain[1]);
    model.direct_s2_u_gain = [ds, ds];
    let dshp = 0.5 * (model.direct_s2_hp_gain[0] + model.direct_s2_hp_gain[1]);
    model.direct_s2_hp_gain = [dshp, dshp];
    symmetrize_w_ro_rows(&mut model.w_ro);
    for k in 0..model.fir_l.len() {
        let v = 0.5 * (model.fir_l[k] + model.fir_r[k]);
        model.fir_l[k] = v;
        model.fir_r[k] = v;
    }
    for kz in &mut model.kautz {
        let re = 0.5 * (kz.c_re_l + kz.c_re_r);
        let im = 0.5 * (kz.c_im_l + kz.c_im_r);
        kz.c_re_l = re;
        kz.c_re_r = re;
        kz.c_im_l = im;
        kz.c_im_r = im;
    }
    for tq in &mut model.transport_quads {
        for lane in 0..4 {
            let v = 0.5 * (tq.wet_tap_l[lane] + tq.wet_tap_r[lane]);
            tq.wet_tap_l[lane] = v;
            tq.wet_tap_r[lane] = v;
        }
    }
    for ov in model.tier_overrides.iter_mut().flatten() {
        symmetrize_prefix(ov);
    }
}

fn eval_mono_tier_lufs_and_phase_lock(
    dnam_bin: &[u8],
    tier: Tier,
    in_mono: &[f64],
    tgt_mono: &[f64],
    warmup: usize,
    uatt_cache: Option<&mut UattCertTargetCache>,
) -> Result<(f64, f32), DnamError> {
    let n = in_mono.len().min(tgt_mono.len());
    let mut vm = SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(dnam_bin, tier, 48_000.0)
        .map_err(|e| DnamError::SchemaValidationError(format!("{e}")))?;
    let lat = vm.get_latency_samples();
    let mut in_pad: Vec<f32> = in_mono[..n].iter().map(|&v| v as f32).collect();
    in_pad.resize(n + lat, 0.0);
    let (mut ol, mut or) = (vec![0.0_f32; n + lat], vec![0.0_f32; n + lat]);
    vm.process_block(&in_pad, &in_pad, &mut ol, &mut or)
        .map_err(|e| DnamError::SchemaValidationError(format!("{e}")))?;
    let mono_out: Vec<f64> = ol[lat..lat + n]
        .iter()
        .zip(&or[lat..lat + n])
        .map(|(&l, &r)| 0.5 * (f64::from(l) + f64::from(r)))
        .collect();
    let lufs = compute_itu_bs1770_lufs(&mono_out, &mono_out, 48_000.0, warmup);

    let phase_lock_db = if n > warmup + 8 {
        if let Some(cache) = uatt_cache {
            cache
                .eval_fast_cert_cached(&mono_out[warmup..n], &mono_out[warmup..n])
                .map_or(0.0, |fast| fast.phase_lock_db as f32)
        } else {
            let mut local = UattCertTargetCache::new(
                &in_mono[warmup..n],
                &tgt_mono[warmup..n],
                &tgt_mono[warmup..n],
                48_000.0,
                0.0,
            )
            .map_err(|e| DnamError::SchemaValidationError(format!("{e}")))?;
            local
                .eval_fast_cert_cached(&mono_out[warmup..n], &mono_out[warmup..n])
                .map_or(0.0, |fast| fast.phase_lock_db as f32)
        }
    } else {
        0.0
    };
    Ok((lufs, phase_lock_db))
}

/// Ensures single-input mono-output `.dnam-bin` models maintain exact L/R symmetry (`L == R`) and
/// `<= 0.05 LU` inter-tier loudness parity under `0.5 * (yl + yr)` mono summing after Pass 5.
pub(super) fn enforce_mono_symmetry_and_lufs_parity(
    dnam_bin: &mut Vec<u8>,
    eval_in_mono: &[f64],
    eval_tgt_mono: &[f64],
    eval_warmup: usize,
    emit_cfg: Pass5EmitConfig,
) -> Result<Option<[f32; 4]>, DnamError> {
    let n = eval_in_mono.len().min(eval_tgt_mono.len());
    let mut uatt_cache = if n > eval_warmup + 8 {
        UattCertTargetCache::new(
            &eval_in_mono[eval_warmup..n],
            &eval_tgt_mono[eval_warmup..n],
            &eval_tgt_mono[eval_warmup..n],
            48_000.0,
            0.0,
        )
        .ok()
    } else {
        None
    };
    let mut model = decode_dnam_bin_to_model(dnam_bin)
        .map_err(|e| DnamError::SchemaValidationError(format!("{e}")))?;
    let mut lufs = [0.0_f64; 4];
    for (ti, &tier) in ALL_TIERS.iter().enumerate() {
        let (lu, _) = eval_mono_tier_lufs_and_phase_lock(
            dnam_bin,
            tier,
            eval_in_mono,
            eval_tgt_mono,
            eval_warmup,
            uatt_cache.as_mut(),
        )?;
        lufs[ti] = lu;
    }
    let lufs_drift = lufs[..3]
        .iter()
        .map(|&lu| (lu - lufs[3]).abs())
        .fold(0.0_f64, f64::max);
    let asym = model_has_lr_asymmetry(&model);
    let collapsed_to_prev: [bool; 4] = [
        false,
        tier_is_collapsed_to_prev(&model, 1),
        tier_is_collapsed_to_prev(&model, 2),
        tier_is_collapsed_to_prev(&model, 3),
    ];
    let collapsed_trim_mismatch = (1..4).any(|ti| {
        collapsed_to_prev[ti]
            && (model.tier_gain_trim[ti] - model.tier_gain_trim[ti - 1]).abs()
                > COLLAPSED_TIER_EQ_TOL
    });
    if !asym && lufs_drift <= MONO_LUFS_DRIFT_MAX_LU && !collapsed_trim_mismatch {
        return Ok(None);
    }

    if asym {
        symmetrize_mono_model_readouts(&mut model);
    }
    sync_collapsed_tier_gain_trims(&mut model, collapsed_to_prev);
    let no_cal_cfg = Pass5EmitConfig {
        calibrate_lufs_trims: false,
        ..emit_cfg
    };
    let mut candidate = encode_model_to_dnam_bin(&model, no_cal_cfg)
        .map_err(|e| DnamError::SchemaValidationError(format!("{e}")))?;

    let (lufs_u, _) = eval_mono_tier_lufs_and_phase_lock(
        &candidate,
        Tier::Ultra,
        eval_in_mono,
        eval_tgt_mono,
        eval_warmup,
        uatt_cache.as_mut(),
    )?;
    if lufs_u > -100.0 {
        for (ti, &tier) in ALL_TIERS[..3].iter().enumerate() {
            if collapsed_to_prev[ti] || (ti + 1..4).all(|k| collapsed_to_prev[k]) {
                continue;
            }
            let (lufs_t, _) = eval_mono_tier_lufs_and_phase_lock(
                &candidate,
                tier,
                eval_in_mono,
                eval_tgt_mono,
                eval_warmup,
                uatt_cache.as_mut(),
            )?;
            if lufs_t > -100.0 {
                let delta_lu = (lufs_u - lufs_t).clamp(-12.0, 12.0);
                model.tier_gain_trim[ti] =
                    (model.tier_gain_trim[ti] * 10.0_f64.powf(delta_lu / 20.0)).clamp(0.0625, 16.0);
            }
        }
        sync_collapsed_tier_gain_trims(&mut model, collapsed_to_prev);
        candidate = encode_model_to_dnam_bin(&model, no_cal_cfg)
            .map_err(|e| DnamError::SchemaValidationError(format!("{e}")))?;
    }

    let mut phase_locks = [0.0_f32; 4];
    for (ti, &tier) in ALL_TIERS.iter().enumerate() {
        let (_, phase_lock_db) = eval_mono_tier_lufs_and_phase_lock(
            &candidate,
            tier,
            eval_in_mono,
            eval_tgt_mono,
            eval_warmup,
            uatt_cache.as_mut(),
        )?;
        phase_locks[ti] = phase_lock_db;
    }
    *dnam_bin = candidate;
    Ok(Some(phase_locks))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dnam_train::encode_model_to_dnam_bin;

    #[test]
    fn test_mono_symmetry_averages_readouts_and_equalizes_tier_lufs() {
        let mut model = SonaModelF64::new(48_000.0);
        model.pre_conv_u_gain = [0.60, 0.30];
        model.direct_s2_u_gain = [0.40, 0.20];
        model.w_ro[0][0] = 0.50;
        model.w_ro[0][1] = 0.10;
        model.fir_l[0] = 0.20;
        model.fir_r[0] = 0.04;
        model.tier_gain_trim = [0.75, 1.0, 1.0, 1.0];

        let mut bin = encode_model_to_dnam_bin(
            &model,
            Pass5EmitConfig {
                calibrate_lufs_trims: false,
                ..Pass5EmitConfig::default()
            },
        )
        .unwrap();
        let n = 1_024_usize;
        let eval_in: Vec<f64> = (0..n).map(|i| 0.3 * (i as f64 * 0.05).sin()).collect();
        let eval_tgt = eval_in.clone();
        let res = enforce_mono_symmetry_and_lufs_parity(
            &mut bin,
            &eval_in,
            &eval_tgt,
            128,
            Pass5EmitConfig::default(),
        )
        .unwrap();
        assert!(
            res.is_some(),
            "expected asymmetric mono model to be repaired"
        );

        let repaired = decode_dnam_bin_to_model(&bin).unwrap();
        assert!(!model_has_lr_asymmetry(&repaired));
        assert!((repaired.pre_conv_u_gain[0] - 0.45).abs() < 1.0e-3);
        assert!((repaired.pre_conv_u_gain[0] - repaired.pre_conv_u_gain[1]).abs() < 1.0e-5);
        assert!((repaired.w_ro[0][0] - repaired.w_ro[0][1]).abs() < 1.0e-5);

        let (lufs_lite, _) =
            eval_mono_tier_lufs_and_phase_lock(&bin, Tier::Lite, &eval_in, &eval_tgt, 128, None)
                .unwrap();
        let (lufs_ultra, _) =
            eval_mono_tier_lufs_and_phase_lock(&bin, Tier::Ultra, &eval_in, &eval_tgt, 128, None)
                .unwrap();
        assert!(
            (lufs_lite - lufs_ultra).abs() <= MONO_LUFS_DRIFT_MAX_LU,
            "Lite={lufs_lite:.4} vs Ultra={lufs_ultra:.4} LUFS"
        );

        let noop = enforce_mono_symmetry_and_lufs_parity(
            &mut bin,
            &eval_in,
            &eval_tgt,
            128,
            Pass5EmitConfig::default(),
        )
        .unwrap();
        assert!(noop.is_none(), "expected second pass to be a clean no-op");
    }

    #[test]
    fn test_mono_symmetry_symmetrizes_kautz_transport_and_tier_overrides() {
        let mut model = SonaModelF64::new(48_000.0);
        model.kautz[0].c_re_l = 0.4;
        model.kautz[0].c_re_r = 0.2;
        model.kautz[0].c_im_l = -0.3;
        model.kautz[0].c_im_r = -0.1;
        model.transport_quads[0].wet_tap_l[0] = 0.5;
        model.transport_quads[0].wet_tap_r[0] = 0.1;

        let mut ov = dnam_train::TierReadoutPrefixF64 {
            pre_conv_u_gain: [0.6, 0.2],
            ..Default::default()
        };
        ov.w_ro[0][0] = 0.4;
        ov.w_ro[0][1] = 0.2;
        ov.fir_l[0] = 0.3;
        ov.fir_r[0] = 0.1;
        ov.kautz_c_re_l[0] = 0.5;
        ov.kautz_c_re_r[0] = 0.1;
        ov.kautz_c_im_l[0] = 0.2;
        ov.kautz_c_im_r[0] = -0.2;
        model.tier_overrides[0] = Some(Box::new(ov));

        assert!(model_has_lr_asymmetry(&model));
        let mut base_sym = model.clone();
        base_sym.kautz[0].c_re_r = base_sym.kautz[0].c_re_l;
        base_sym.kautz[0].c_im_r = base_sym.kautz[0].c_im_l;
        base_sym.transport_quads[0].wet_tap_r[0] = base_sym.transport_quads[0].wet_tap_l[0];
        // Still asymmetric inside tier_overrides[0]!
        assert!(model_has_lr_asymmetry(&base_sym));

        symmetrize_mono_model_readouts(&mut model);
        assert!(!model_has_lr_asymmetry(&model));
        assert!((model.kautz[0].c_re_l - 0.3).abs() < 1.0e-12);
        assert!((model.transport_quads[0].wet_tap_l[0] - 0.3).abs() < 1.0e-12);
        let ov_after = model.tier_overrides[0].as_ref().unwrap();
        assert!((ov_after.pre_conv_u_gain[0] - 0.4).abs() < 1.0e-12);
        assert!((ov_after.kautz_c_im_l[0] - 0.0).abs() < 1.0e-12);
    }

    #[test]
    fn test_mono_symmetry_preserves_bit_exact_collapsed_full_pro_ultra_parity() {
        let mut model = SonaModelF64::new(48_000.0);
        model.pre_conv_u_gain = [0.60, 0.40];
        model.fir_l[0] = 0.25;
        model.fir_r[0] = 0.15;
        model.fir_l[32] = 0.12;
        model.fir_r[32] = 0.08;
        model.w_ro[16][0] = 0.30;
        model.w_ro[16][1] = 0.10;
        model.tier_gain_trim = [0.70, 0.999_023_437_5, 1.0, 1.0];

        let mut ov_lite = dnam_train::TierReadoutPrefixF64 {
            pre_conv_u_gain: [0.60, 0.40],
            ..Default::default()
        };
        ov_lite.fir_l[0] = 0.25;
        ov_lite.fir_r[0] = 0.15;

        let mut ov_full = ov_lite.clone();
        ov_full.fir_l[32] = 0.12;
        ov_full.fir_r[32] = 0.08;
        ov_full.w_ro[16][0] = 0.30;
        ov_full.w_ro[16][1] = 0.10;

        model.tier_overrides = [
            Some(Box::new(ov_lite)),
            Some(Box::new(ov_full.clone())),
            Some(Box::new(ov_full.clone())),
            Some(Box::new(ov_full)),
        ];
        model.prefix_override_needed = [false, true, true, true];

        let mut bin = encode_model_to_dnam_bin(
            &model,
            Pass5EmitConfig {
                calibrate_lufs_trims: false,
                ..Pass5EmitConfig::default()
            },
        )
        .unwrap();
        let n = 1_024_usize;
        let eval_in: Vec<f64> = (0..n).map(|i| 0.3 * (i as f64 * 0.07).sin()).collect();
        let eval_tgt = eval_in.clone();
        let res = enforce_mono_symmetry_and_lufs_parity(
            &mut bin,
            &eval_in,
            &eval_tgt,
            128,
            Pass5EmitConfig::default(),
        )
        .unwrap()
        .expect("expected collapsed mono repair");

        assert_eq!(res[1].to_bits(), res[2].to_bits(), "Full vs Pro bits");
        assert_eq!(res[2].to_bits(), res[3].to_bits(), "Pro vs Ultra bits");

        let repaired = decode_dnam_bin_to_model(&bin).unwrap();
        assert_eq!(
            repaired.tier_gain_trim[1].to_bits(),
            repaired.tier_gain_trim[2].to_bits()
        );
        assert_eq!(
            repaired.tier_gain_trim[2].to_bits(),
            repaired.tier_gain_trim[3].to_bits()
        );

        let mut renders = [Vec::<f32>::new(), Vec::new(), Vec::new()];
        let x32: Vec<f32> = eval_in.iter().map(|&v| v as f32).collect();
        for (idx, tier) in [Tier::Full, Tier::Pro, Tier::Ultra].into_iter().enumerate() {
            let mut vm =
                SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, tier, 48_000.0).unwrap();
            let mut ol = vec![0.0_f32; n];
            let mut or = vec![0.0_f32; n];
            vm.process_block(&x32, &x32, &mut ol, &mut or).unwrap();
            renders[idx] = ol;
        }
        assert_eq!(renders[0], renders[1], "Full vs Pro audio not bit-exact");
        assert_eq!(renders[1], renders[2], "Pro vs Ultra audio not bit-exact");
    }
}
