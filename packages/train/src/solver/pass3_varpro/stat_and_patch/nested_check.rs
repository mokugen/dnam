//! Zero-anchor nested prefix patch shortcut and monotonicity verification for `STAT` WLS
//! readout patching (`ref[train.pipeline.nested-varpro-schur]`).

use crate::error::TrainError;
use crate::wide_gram::uplo_u_packed_len;

use super::super::super::model::SonaModelF64;
use super::super::features::fir_basis::{
    HostFirLinearBasis, extract_fir_taps_from_weights, fir_tap_col_map, tier_prep_len,
};
use super::super::features::{StereoFeatureSet, unpack_weights_into_prefix};
use super::super::gram_snap::{build_tier_col_wire_specs, snap_weights_gram_coordinate};
use super::solve::{
    LtasStemSnapshot, OzakiStemChannel, StereoOzakiRefineCtx, eval_quad_error_channel,
    nested_prefixes_ltas_monotone, pack_existing_weights_for_tier,
    refine_stereo_ozaki_if_single_stem, snap_prefix_readout_weights, solve_anchored_uplo_u,
};

pub(super) struct NestedZeroAnchorCtx<'a> {
    pub dims: [usize; 4],
    pub active_fir_taps: usize,
    pub pc_gain: [f64; 2],
    pub gram_l_acc: &'a [f64],
    pub gram_r_acc: &'a [f64],
    pub rhs_l_acc: &'a [Vec<f64>; 4],
    pub rhs_r_acc: &'a [Vec<f64>; 4],
    pub y_sq_l_acc: [f64; 4],
    pub y_sq_r_acc: [f64; 4],
    pub single_stem_fset: Option<&'a (StereoFeatureSet, f64, usize)>,
    pub ltas_check_stem: Option<&'a LtasStemSnapshot>,
}

/// Attempts the fast zero-anchor nested `Ultra` solve across `[Lite, Full, Pro, Ultra]`,
/// committing unified prefix readouts when per-channel error and LTAS remain monotone.
pub(super) fn try_patch_nested_zero_anchor(
    model: &mut SonaModelF64,
    ctx: &NestedZeroAnchorCtx<'_>,
) -> Result<bool, TrainError> {
    let d_ultra = ctx.dims[3];
    let (w0_l, w0_r, is_broadband) = pack_existing_weights_for_tier(model, ctx.active_fir_taps, 3);
    let zero_anchor_u = w0_l.iter().chain(&w0_r).all(|&v| v == 0.0);
    if !zero_anchor_u {
        return Ok(false);
    }

    let mut sol_l = solve_anchored_uplo_u(
        ctx.gram_l_acc,
        &ctx.rhs_l_acc[3],
        &w0_l,
        &is_broadband,
        d_ultra,
    )?;
    let mut sol_r = solve_anchored_uplo_u(
        ctx.gram_r_acc,
        &ctx.rhs_r_acc[3],
        &w0_r,
        &is_broadband,
        d_ultra,
    )?;
    if let Some((fset, sw, sm)) = ctx.single_stem_fset {
        refine_stereo_ozaki_if_single_stem(
            &mut sol_l,
            &mut sol_r,
            &StereoOzakiRefineCtx {
                left: OzakiStemChannel {
                    feats: &fset.feats_l_post,
                    tgts: &fset.tgts_l_post,
                    num_frames: *sm,
                    weight: *sw,
                },
                right: OzakiStemChannel {
                    feats: &fset.feats_r_post,
                    tgts: &fset.tgts_r_post,
                    num_frames: *sm,
                    weight: *sw,
                },
                w0_l: &w0_l,
                w0_r: &w0_r,
                dim: d_ultra,
            },
        );
    }
    if ctx.active_fir_taps > 0 && (model.sample_rate_hz - 48_000.0).abs() > 1.0e-6 {
        let basis_u =
            HostFirLinearBasis::new(model.sample_rate_hz, tier_prep_len(3, ctx.active_fir_taps));
        let tap_cols = fir_tap_col_map(3, ctx.active_fir_taps);
        let mut fl = extract_fir_taps_from_weights(&sol_l.sol, 3, ctx.active_fir_taps);
        if !basis_u.compensate_fir_for_vm_dc_norm(&mut fl, ctx.active_fir_taps) {
            let _ = basis_u.dc_constraint_vector_and_enforce_with_gram(
                &mut sol_l.sol,
                ctx.gram_l_acc,
                d_ultra,
                &tap_cols,
            );
        }
        let mut fr = extract_fir_taps_from_weights(&sol_r.sol, 3, ctx.active_fir_taps);
        if !basis_u.compensate_fir_for_vm_dc_norm(&mut fr, ctx.active_fir_taps) {
            let _ = basis_u.dc_constraint_vector_and_enforce_with_gram(
                &mut sol_r.sol,
                ctx.gram_r_acc,
                d_ultra,
                &tap_cols,
            );
        }
    }

    let col_specs_nested = build_tier_col_wire_specs(3, ctx.active_fir_taps, false);
    let wl_snap = snap_weights_gram_coordinate(
        &sol_l.sol,
        ctx.gram_l_acc,
        &sol_l.lambda_diag,
        &col_specs_nested,
    );
    let wr_snap = snap_weights_gram_coordinate(
        &sol_r.sol,
        ctx.gram_r_acc,
        &sol_r.lambda_diag,
        &col_specs_nested,
    );

    let mut err_nested_l = [0.0_f64; 4];
    let mut err_nested_r = [0.0_f64; 4];
    for ti in 0..4 {
        let dt = ctx.dims[ti];
        let p_sub = uplo_u_packed_len(dt);
        err_nested_l[ti] = eval_quad_error_channel(
            &wl_snap[..dt],
            &ctx.gram_l_acc[..p_sub],
            &ctx.rhs_l_acc[ti],
            ctx.y_sq_l_acc[ti],
        );
        err_nested_r[ti] = eval_quad_error_channel(
            &wr_snap[..dt],
            &ctx.gram_r_acc[..p_sub],
            &ctx.rhs_r_acc[ti],
            ctx.y_sq_r_acc[ti],
        );
    }
    let per_ch_err_mono = (1..4).all(|t| {
        err_nested_l[t] <= err_nested_l[t - 1] + 1.0e-10
            && err_nested_r[t] <= err_nested_r[t - 1] + 1.0e-10
    });
    let nested_ltas_ok = !per_ch_err_mono
        || ctx
            .ltas_check_stem
            .is_none_or(|snap| nested_prefixes_ltas_monotone(snap, &ctx.dims, &wl_snap, &wr_snap));
    if !(per_ch_err_mono && nested_ltas_ok) {
        return Ok(false);
    }

    let mut pfx = unpack_weights_into_prefix(
        &wl_snap,
        &wr_snap,
        ctx.active_fir_taps,
        ctx.pc_gain,
        3,
        model,
    );
    snap_prefix_readout_weights(&mut pfx);
    if ctx.active_fir_taps > 0 && (model.sample_rate_hz - 48_000.0).abs() > 1.0e-6 {
        for ti_low in 0..3_usize {
            let pfx_low = unpack_weights_into_prefix(
                &wl_snap[..ctx.dims[ti_low]],
                &wr_snap[..ctx.dims[ti_low]],
                ctx.active_fir_taps,
                ctx.pc_gain,
                ti_low,
                model,
            );
            let fir_cap = ctx
                .active_fir_taps
                .min(dnam_vm::Tier::ALL[ti_low].early_fir_taps());
            let differs = pfx_low.fir_l[..fir_cap]
                .iter()
                .zip(&pfx.fir_l[..fir_cap])
                .chain(pfx_low.fir_r[..fir_cap].iter().zip(&pfx.fir_r[..fir_cap]))
                .any(|(&a, &b)| (a - b).abs() > 1.0e-5);
            if differs {
                return Ok(false);
            }
        }
    }
    model.direct_s2_u_gain = pfx.direct_s2_u_gain;
    model.direct_s2_hp_gain = pfx.direct_s2_hp_gain;
    model.pre_conv_u_gain = pfx.pre_conv_u_gain;
    model.pre_conv_hp_gain = pfx.pre_conv_hp_gain;
    for l in 0..40 {
        model.w_ro[l][6..12].copy_from_slice(&pfx.w_ro[l][6..12]);
    }
    model.fir_l = pfx.fir_l;
    model.fir_r = pfx.fir_r;
    model.prefix_override_needed = [false; 4];
    model.tier_overrides = [None, None, None, None];
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::super::{
        PatchReadoutOptions, patch_model_readouts_weighted_cholesky,
        patch_model_readouts_weighted_cholesky_with_options,
    };
    use crate::runner::TrainRunner;
    use crate::solver::model::SonaModelF64;
    use crate::solver::pass5_emit::{Pass5EmitConfig, encode_model_to_dnam_bin};
    use dnam_vm::math::DefaultMathBackend;
    use dnam_vm::{SonaVm, Tier};

    #[test]
    fn test_stat_patch_off48k_fir_parity_and_nan_coherence_fail_closed() {
        let runner = TrainRunner::cpu();
        let sr = 96_000.0_f64;
        let n = 1_024_usize;
        let mut x = vec![0.0_f64; n];
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        for slot in &mut x {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *slot = ((seed >> 33) as f64) / ((1_u64 << 31) as f64) - 0.5;
        }

        let mut truth = SonaModelF64::new(sr);
        truth.active_fir_taps = 64;
        truth.pre_conv_u_gain = [1.0, 1.0];
        truth.fir_l[2] = 0.45;
        truth.fir_l[18] = -0.22;
        truth.fir_l[40] = 0.14;
        truth.fir_r[4] = 0.38;
        truth.fir_r[38] = -0.19;
        let truth_bin = encode_model_to_dnam_bin(&truth, Pass5EmitConfig::default()).unwrap();
        let mut vm_truth =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&truth_bin, Tier::Ultra, sr as f32)
                .unwrap();
        let lat_t = vm_truth.get_latency_samples();
        let mut x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        x32.resize(n + lat_t, 0.0);
        let (mut tl32, mut tr32) = (vec![0.0_f32; n + lat_t], vec![0.0_f32; n + lat_t]);
        vm_truth
            .process_block(&x32, &x32, &mut tl32, &mut tr32)
            .unwrap();
        let tgt_l: Vec<f64> = tl32[lat_t..lat_t + n]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        let tgt_r: Vec<f64> = tr32[lat_t..lat_t + n]
            .iter()
            .map(|&v| f64::from(v))
            .collect();

        let mut cand = SonaModelF64::new(sr);
        cand.direct_s2_u_gain = [0.0, 0.0];
        cand.active_fir_taps = 64;
        cand.pre_conv_u_gain = [1.0, 1.0];
        patch_model_readouts_weighted_cholesky(
            &runner,
            &mut cand,
            &[(&x, &x, &tgt_l, &tgt_r, 1.0)],
            128,
        )
        .unwrap();

        let bin = encode_model_to_dnam_bin(&cand, Pass5EmitConfig::default()).unwrap();
        let mut vm =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Ultra, sr as f32)
                .unwrap();
        let lat = vm.get_latency_samples();
        let mut x32_b: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        x32_b.resize(n + lat, 0.0);
        let (mut ol, mut or) = (vec![0.0_f32; n + lat], vec![0.0_f32; n + lat]);
        vm.process_block(&x32_b, &x32_b, &mut ol, &mut or).unwrap();
        let sig_e: f64 = (128..n).map(|t| tgt_l[t].powi(2) + tgt_r[t].powi(2)).sum();
        let err_e: f64 = (128..n)
            .map(|t| {
                (tgt_l[t] - f64::from(ol[lat + t])).powi(2)
                    + (tgt_r[t] - f64::from(or[lat + t])).powi(2)
            })
            .sum();
        let besr_db = 10.0 * (err_e.max(1.0e-20) / sig_e.max(1.0e-20)).log10();
        assert!(besr_db < -60.0, "off-48k STAT patch besr_db={besr_db:.2}");

        // NaN phase_coherence fails closed in STAT patch (preserves existing readouts).
        let saved_fir_l = cand.fir_l;
        patch_model_readouts_weighted_cholesky_with_options(
            &runner,
            &mut cand,
            &[(&x, &x, &tgt_l, &tgt_r, 1.0)],
            128,
            PatchReadoutOptions {
                phase_coherence: f64::NAN,
                ..PatchReadoutOptions::default()
            },
        )
        .unwrap();
        assert_eq!(cand.fir_l, saved_fir_l);
    }
}
