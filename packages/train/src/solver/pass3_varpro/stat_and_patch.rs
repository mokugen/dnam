//! SSOT `STAT` `256 × 256` `uplo='U'` sufficient-statistics extraction and multi-stem
//! weighted `G_ERB` Cholesky readout patching over `SonaModelF64`
//! (`ref[train.pipeline.nested-varpro-schur]`).

mod assemble;
mod nested_check;
mod solve;

pub use assemble::extract_stat_256d_gram;

use crate::error::TrainError;
use crate::perceptual::{UattCertTargetCache, is_phase_coherent};
use crate::runner::{ActiveComputeBackend, TrainRunner};
use crate::wide_gram::uplo_u_packed_len;

use super::super::model::{SonaModelF64, StereoTrainingPairs};
use super::erb_whitening::ErbWhiteningFilter;
use super::eval_hp_post_for_ro;
use super::features::fir_basis::{
    HostFirLinearBasis, extract_fir_taps_from_weights, fir_tap_col_map, tier_prep_len,
};
use super::features::{
    StereoFeatureSet, TIER_KAUTZ_CAPS, build_pass3_feature_sets, has_higher_tier_wet_op_t,
    has_upper_tier_wet_op_t, unpack_weights_into_prefix,
};
use super::gram_snap::{build_tier_col_wire_specs, snap_weights_gram_coordinate};
use assemble::{
    StereoGramFeatures, StereoGramRhs, accumulate_weighted_stereo_gram_rhs,
    assemble_stereo_gram_rhs,
};
use nested_check::{NestedZeroAnchorCtx, try_patch_nested_zero_anchor};
use solve::{
    LtasStemSnapshot, OzakiStemChannel, StereoOzakiRefineCtx, compute_col_rhs_f64,
    pack_existing_weights_for_tier, refine_stereo_ozaki_if_single_stem,
    snap_prefix_readout_weights, solve_anchored_uplo_u,
};

/// Borrowed stereo stem tuple `(in_l, in_r, target_l, target_r, weight)` passed to
/// [`patch_model_readouts_weighted_cholesky`].
pub type WeightedReadoutStem<'a> = (&'a [f64], &'a [f64], &'a [f64], &'a [f64], f64);

/// Coherence and external noise configuration for [`patch_model_readouts_weighted_cholesky_with_options`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PatchReadoutOptions {
    /// Target repeatability phase coherence (`gamma_phase^2`); `<= 0.15` preserves existing readouts.
    pub phase_coherence: f64,
    /// Per-macro-region coherence mask `[LF, MF, HF]` used by 36-ERB whitening.
    pub reg_coherent: [bool; 3],
    /// Measured external capture noise floor variance added per ERB band.
    pub external_noise_sq: f64,
}

impl Default for PatchReadoutOptions {
    fn default() -> Self {
        Self {
            phase_coherence: 1.0,
            reg_coherent: [true; 3],
            external_noise_sq: 0.0,
        }
    }
}

/// Solves a fast weighted multi-stem `G_ERB` `uplo='U'` Cholesky readout patch across all 4 nested
/// tiers while leaving all non-readout core, Kautz, and `Op-T` parameters untouched.
pub fn patch_model_readouts_weighted_cholesky(
    runner: &TrainRunner,
    model: &mut SonaModelF64,
    stems: &[WeightedReadoutStem<'_>],
    warmup: usize,
) -> Result<(), TrainError> {
    patch_model_readouts_weighted_cholesky_with_options(
        runner,
        model,
        stems,
        warmup,
        PatchReadoutOptions::default(),
    )
}

/// Coherence-aware entry point for [`patch_model_readouts_weighted_cholesky`]: skips readout
/// overwriting when `options.phase_coherence <= 0.15` and otherwise solves `G_ERB` WLS.
pub fn patch_model_readouts_weighted_cholesky_with_options(
    runner: &TrainRunner,
    model: &mut SonaModelF64,
    stems: &[WeightedReadoutStem<'_>],
    warmup: usize,
    options: PatchReadoutOptions,
) -> Result<(), TrainError> {
    if !is_phase_coherent(options.phase_coherence) {
        return Ok(());
    }
    let force_wide192 = matches!(
        runner.active_backend(),
        ActiveComputeBackend::CpuSimd { .. }
    );
    patch_model_readouts_weighted_cholesky_inner(
        runner,
        model,
        stems,
        warmup,
        force_wide192,
        options,
    )
}

fn patch_model_readouts_weighted_cholesky_inner(
    runner: &TrainRunner,
    model: &mut SonaModelF64,
    stems: &[WeightedReadoutStem<'_>],
    warmup: usize,
    force_wide192: bool,
    options: PatchReadoutOptions,
) -> Result<(), TrainError> {
    if stems.is_empty() {
        return Err(TrainError::InvalidDimensions {
            context: "patch_model_readouts_weighted_cholesky",
            expected: 1,
            actual: 0,
        });
    }

    let active_k = model.active_kautz_pairs.min(model.kautz.len());
    let mut total_dims: Option<[usize; 4]> = None;
    let mut active_fir_taps = 0_usize;
    let mut pc_gain = model.pre_conv_u_gain;
    let mut gram_l_acc = Vec::new();
    let mut rhs_l_acc = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut gram_r_acc = Vec::new();
    let mut rhs_r_acc = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut y_sq_l_acc = [0.0_f64; 4];
    let mut y_sq_r_acc = [0.0_f64; 4];
    let mut tier_opt_acc: [Option<StereoGramRhs>; 3] = [None, None, None];
    let mut single_stem_fset: Option<(StereoFeatureSet, f64, usize)> = None;
    let mut ltas_check_stem: Option<LtasStemSnapshot> = None;
    let mut used_stems = 0_usize;

    for &(in_l, in_r, tgt_l, tgt_r, weight) in stems {
        if !weight.is_finite() || weight <= 0.0 {
            continue;
        }
        let n = in_l.len().min(in_r.len()).min(tgt_l.len()).min(tgt_r.len());
        let w = warmup.min(n / 4);
        let m = n.saturating_sub(w);
        if m < 32 {
            continue;
        }
        let pairs = StereoTrainingPairs {
            in_l: &in_l[..n],
            in_r: &in_r[..n],
            target_l: &tgt_l[..n],
            target_r: &tgt_r[..n],
        };
        let opts = super::Pass3VarProOptions::default();
        let mut fset = build_pass3_feature_sets(runner, model, &pairs, w, opts)?;
        let hp_l = eval_hp_post_for_ro(
            model,
            &fset.raw_l_col0,
            fset.raw_l_2x.as_deref(),
            model.ro_pole_48k,
            w,
            false,
            4,
        );
        let hp_r = eval_hp_post_for_ro(
            model,
            &fset.raw_r_col0,
            fset.raw_r_2x.as_deref(),
            model.ro_pole_48k,
            w,
            true,
            4,
        );
        fset.feats_l_post[m..(2 * m)].copy_from_slice(&hp_l);
        fset.feats_r_post[m..(2 * m)].copy_from_slice(&hp_r);

        let dim = fset.dims[3];
        let mut fset_w = fset.clone();
        if m >= 256 {
            let erb_l = UattCertTargetCache::new(
                &pairs.in_l[w..n],
                &pairs.target_l[w..n],
                &pairs.target_l[w..n],
                model.sample_rate_hz,
                options.external_noise_sq,
            )?;
            let erb_r = if pairs.in_l[w..n] == pairs.in_r[w..n]
                && pairs.target_l[w..n] == pairs.target_r[w..n]
            {
                None
            } else {
                Some(UattCertTargetCache::new(
                    &pairs.in_r[w..n],
                    &pairs.target_r[w..n],
                    &pairs.target_r[w..n],
                    model.sample_rate_hz,
                    options.external_noise_sq,
                )?)
            };
            let wl_flt = ErbWhiteningFilter::from_uatt_cache(
                &erb_l,
                &fset_w.tgts_l_post,
                options.external_noise_sq,
                options.reg_coherent,
            )?;
            let wr_flt = match erb_r.as_ref() {
                Some(er) => ErbWhiteningFilter::from_uatt_cache(
                    er,
                    &fset_w.tgts_r_post,
                    options.external_noise_sq,
                    options.reg_coherent,
                )?,
                None if fset_w.tgts_l_post == fset_w.tgts_r_post => wl_flt.clone(),
                None => ErbWhiteningFilter::from_uatt_cache(
                    &erb_l,
                    &fset_w.tgts_r_post,
                    options.external_noise_sq,
                    options.reg_coherent,
                )?,
            };
            wl_flt.filter_col_major_matrix_and_target(
                &mut fset_w.feats_l_post,
                &mut fset_w.tgts_l_post,
                dim,
            )?;
            wr_flt.filter_col_major_matrix_and_target(
                &mut fset_w.feats_r_post,
                &mut fset_w.tgts_r_post,
                dim,
            )?;
            let mut tier_col_w_l: Vec<Vec<f32>> = Vec::with_capacity(3);
            let mut tier_col_w_r: Vec<Vec<f32>> = Vec::with_capacity(3);
            for ti in 0..3 {
                tier_col_w_l.push(wl_flt.filter_col_f32(&fset.tier_tgts_l_prefix[ti])?);
                tier_col_w_r.push(wr_flt.filter_col_f32(&fset.tier_tgts_r_prefix[ti])?);
            }
            for ti in 0..3 {
                fset_w.tier_tgts_l_prefix[ti] = tier_col_w_l[ti].clone();
                fset_w.tier_tgts_r_prefix[ti] = tier_col_w_r[ti].clone();
                let dim_t = fset_w.dims[ti];
                let (raw_l_2x, raw_r_2x) = (fset_w.raw_l_2x.as_deref(), fset_w.raw_r_2x.as_deref());
                if let Some((ref mut fl_t, ref mut fr_t)) = fset_w.tier_opt_feats_post[ti] {
                    let ht_l = eval_hp_post_for_ro(
                        model,
                        &fset_w.raw_l_col0,
                        raw_l_2x,
                        model.ro_pole_48k,
                        w,
                        false,
                        ti + 1,
                    );
                    let ht_r = eval_hp_post_for_ro(
                        model,
                        &fset_w.raw_r_col0,
                        raw_r_2x,
                        model.ro_pole_48k,
                        w,
                        true,
                        ti + 1,
                    );
                    fl_t[m..(2 * m)].copy_from_slice(&ht_l);
                    fr_t[m..(2 * m)].copy_from_slice(&ht_r);
                    let mut dummy_tgt = fset_w.tier_tgts_l_prefix[ti].clone();
                    wl_flt.filter_col_major_matrix_and_target(fl_t, &mut dummy_tgt, dim_t)?;
                    let mut dummy_tgt_r = fset_w.tier_tgts_r_prefix[ti].clone();
                    wr_flt.filter_col_major_matrix_and_target(fr_t, &mut dummy_tgt_r, dim_t)?;
                }
            }
        } else {
            for ti in 0..3 {
                let (raw_l_2x, raw_r_2x) = (fset_w.raw_l_2x.as_deref(), fset_w.raw_r_2x.as_deref());
                if let Some((ref mut fl_t, ref mut fr_t)) = fset_w.tier_opt_feats_post[ti] {
                    let ht_l = eval_hp_post_for_ro(
                        model,
                        &fset_w.raw_l_col0,
                        raw_l_2x,
                        model.ro_pole_48k,
                        w,
                        false,
                        ti + 1,
                    );
                    let ht_r = eval_hp_post_for_ro(
                        model,
                        &fset_w.raw_r_col0,
                        raw_r_2x,
                        model.ro_pole_48k,
                        w,
                        true,
                        ti + 1,
                    );
                    fl_t[m..(2 * m)].copy_from_slice(&ht_l);
                    fr_t[m..(2 * m)].copy_from_slice(&ht_r);
                }
            }
        }

        let StereoGramRhs {
            gram_l: gl,
            rhs_l: rl_v,
            gram_r: gr,
            rhs_r: rr_v,
        } = assemble_stereo_gram_rhs(
            runner,
            &StereoGramFeatures {
                feats_l: &fset_w.feats_l_post,
                feats_r: &fset_w.feats_r_post,
                tgts_l: &fset_w.tgts_l_post,
                tgts_r: &fset_w.tgts_r_post,
                num_frames: m,
                dim,
                force_wide192,
            },
        )?;

        if gram_l_acc.is_empty() {
            total_dims = Some(fset_w.dims);
            active_fir_taps = fset_w.active_fir_taps;
            pc_gain = fset_w.pc_gain;
            gram_l_acc = vec![0.0; gl.len()];
            gram_r_acc = vec![0.0; gr.len()];
            for ti in 0..4 {
                rhs_l_acc[ti] = vec![0.0; fset_w.dims[ti]];
                rhs_r_acc[ti] = vec![0.0; fset_w.dims[ti]];
            }
        }
        for (dst, &val) in gram_l_acc.iter_mut().zip(&gl) {
            *dst += weight * val;
        }
        for (dst, &val) in gram_r_acc.iter_mut().zip(&gr) {
            *dst += weight * val;
        }
        for (ti, &dim_t) in fset_w.dims.iter().enumerate() {
            let tl = fset_w.tier_tgts_l(ti);
            let tr = fset_w.tier_tgts_r(ti);
            let e_yl: f64 = tl.iter().map(|&yl| f64::from(yl) * f64::from(yl)).sum();
            let e_yr: f64 = tr.iter().map(|&yr| f64::from(yr) * f64::from(yr)).sum();
            y_sq_l_acc[ti] += weight * e_yl;
            y_sq_r_acc[ti] += weight * e_yr;

            if ti == 3 || (active_k <= TIER_KAUTZ_CAPS[ti] && !has_higher_tier_wet_op_t(model, ti))
            {
                for (dst, &val) in rhs_l_acc[ti].iter_mut().zip(&rl_v[..dim_t]) {
                    *dst += weight * val;
                }
                for (dst, &val) in rhs_r_acc[ti].iter_mut().zip(&rr_v[..dim_t]) {
                    *dst += weight * val;
                }
            } else {
                let rl_ti = compute_col_rhs_f64(&fset_w.feats_l_post, tl, m, dim_t);
                let rr_ti = compute_col_rhs_f64(&fset_w.feats_r_post, tr, m, dim_t);
                for (dst, &val) in rhs_l_acc[ti].iter_mut().zip(&rl_ti) {
                    *dst += weight * val;
                }
                for (dst, &val) in rhs_r_acc[ti].iter_mut().zip(&rr_ti) {
                    *dst += weight * val;
                }
            }
        }

        for ti in 0..3 {
            let dim_t = fset_w.dims[ti];
            if let Some((ref fl_t, ref fr_t)) = fset_w.tier_opt_feats_post[ti] {
                let step_opt = assemble_stereo_gram_rhs(
                    runner,
                    &StereoGramFeatures {
                        feats_l: fl_t,
                        feats_r: fr_t,
                        tgts_l: &fset_w.tier_tgts_l_prefix[ti],
                        tgts_r: &fset_w.tier_tgts_r_prefix[ti],
                        num_frames: m,
                        dim: dim_t,
                        force_wide192,
                    },
                )?;
                accumulate_weighted_stereo_gram_rhs(&mut tier_opt_acc[ti], &step_opt, weight);
            }
        }

        used_stems += 1;
        if used_stems == 1 && !has_upper_tier_wet_op_t(model) {
            ltas_check_stem = Some(LtasStemSnapshot {
                feats_l: fset.feats_l_post.clone(),
                feats_r: fset.feats_r_post.clone(),
                tgts_l: fset.tgts_l_post.clone(),
                tgts_r: fset.tgts_r_post.clone(),
                in_l64: pairs.in_l[w..n].to_vec(),
                in_r64: pairs.in_r[w..n].to_vec(),
                raw_l64: pairs.target_l[w..n].to_vec(),
                raw_r64: pairs.target_r[w..n].to_vec(),
                num_frames: m,
                sr_hz: model.sample_rate_hz,
            });
        } else {
            ltas_check_stem = None;
        }
        if !force_wide192 {
            single_stem_fset = if used_stems == 1 {
                Some((fset_w, weight, m))
            } else {
                None
            };
        }
    }

    let Some(dims) = total_dims else {
        return Err(TrainError::InvalidDimensions {
            context: "patch_model_readouts_weighted_cholesky",
            expected: 32,
            actual: used_stems,
        });
    };

    let has_upper_opt = has_upper_tier_wet_op_t(model);
    if !has_upper_opt
        && try_patch_nested_zero_anchor(
            model,
            &NestedZeroAnchorCtx {
                dims,
                active_fir_taps,
                pc_gain,
                gram_l_acc: &gram_l_acc,
                gram_r_acc: &gram_r_acc,
                rhs_l_acc: &rhs_l_acc,
                rhs_r_acc: &rhs_r_acc,
                y_sq_l_acc,
                y_sq_r_acc,
                single_stem_fset: single_stem_fset.as_ref(),
                ltas_check_stem: ltas_check_stem.as_ref(),
            },
        )?
    {
        return Ok(());
    }

    for (ti, &dim_t) in dims.iter().enumerate() {
        let packed_len = uplo_u_packed_len(dim_t);
        let (w0_l, w0_r, is_broadband) = pack_existing_weights_for_tier(model, active_fir_taps, ti);
        let use_tier_opt = ti < 3 && tier_opt_acc[ti].is_some();
        let (mut sol_l, mut sol_r, gl_use, gr_use) =
            if use_tier_opt && let Some(ref acc_opt) = tier_opt_acc[ti] {
                (
                    solve_anchored_uplo_u(
                        &acc_opt.gram_l,
                        &acc_opt.rhs_l,
                        &w0_l,
                        &is_broadband,
                        dim_t,
                    )?,
                    solve_anchored_uplo_u(
                        &acc_opt.gram_r,
                        &acc_opt.rhs_r,
                        &w0_r,
                        &is_broadband,
                        dim_t,
                    )?,
                    acc_opt.gram_l.as_slice(),
                    acc_opt.gram_r.as_slice(),
                )
            } else {
                (
                    solve_anchored_uplo_u(
                        &gram_l_acc[..packed_len],
                        &rhs_l_acc[ti],
                        &w0_l,
                        &is_broadband,
                        dim_t,
                    )?,
                    solve_anchored_uplo_u(
                        &gram_r_acc[..packed_len],
                        &rhs_r_acc[ti],
                        &w0_r,
                        &is_broadband,
                        dim_t,
                    )?,
                    &gram_l_acc[..packed_len],
                    &gram_r_acc[..packed_len],
                )
            };
        if let Some((ref fset, sw, sm)) = single_stem_fset {
            let (fl, tl, fr, tr) =
                if use_tier_opt && let Some((ref fl_t, ref fr_t)) = fset.tier_opt_feats_post[ti] {
                    (
                        fl_t.as_slice(),
                        fset.tier_tgts_l(ti),
                        fr_t.as_slice(),
                        fset.tier_tgts_r(ti),
                    )
                } else {
                    (
                        fset.feats_l_post.as_slice(),
                        fset.tier_tgts_l(ti),
                        fset.feats_r_post.as_slice(),
                        fset.tier_tgts_r(ti),
                    )
                };
            refine_stereo_ozaki_if_single_stem(
                &mut sol_l,
                &mut sol_r,
                &StereoOzakiRefineCtx {
                    left: OzakiStemChannel {
                        feats: fl,
                        tgts: tl,
                        num_frames: sm,
                        weight: sw,
                    },
                    right: OzakiStemChannel {
                        feats: fr,
                        tgts: tr,
                        num_frames: sm,
                        weight: sw,
                    },
                    w0_l: &w0_l,
                    w0_r: &w0_r,
                    dim: dim_t,
                },
            );
        }
        if active_fir_taps > 0 && (model.sample_rate_hz - 48_000.0).abs() > 1.0e-6 {
            let basis =
                HostFirLinearBasis::new(model.sample_rate_hz, tier_prep_len(ti, active_fir_taps));
            let tap_cols = fir_tap_col_map(ti, active_fir_taps);
            let mut fl = extract_fir_taps_from_weights(&sol_l.sol, ti, active_fir_taps);
            if !basis.compensate_fir_for_vm_dc_norm(&mut fl, active_fir_taps) {
                let _ = basis.dc_constraint_vector_and_enforce_with_gram(
                    &mut sol_l.sol,
                    gl_use,
                    dim_t,
                    &tap_cols,
                );
            }
            let mut fr = extract_fir_taps_from_weights(&sol_r.sol, ti, active_fir_taps);
            if !basis.compensate_fir_for_vm_dc_norm(&mut fr, active_fir_taps) {
                let _ = basis.dc_constraint_vector_and_enforce_with_gram(
                    &mut sol_r.sol,
                    gr_use,
                    dim_t,
                    &tap_cols,
                );
            }
        }
        let col_specs = build_tier_col_wire_specs(ti, active_fir_taps, true);
        let wl_snap =
            snap_weights_gram_coordinate(&sol_l.sol, gl_use, &sol_l.lambda_diag, &col_specs);
        let wr_snap =
            snap_weights_gram_coordinate(&sol_r.sol, gr_use, &sol_r.lambda_diag, &col_specs);
        let mut pfx =
            unpack_weights_into_prefix(&wl_snap, &wr_snap, active_fir_taps, pc_gain, ti, model);
        snap_prefix_readout_weights(&mut pfx);
        if ti == 3 {
            model.direct_s2_u_gain = pfx.direct_s2_u_gain;
            model.direct_s2_hp_gain = pfx.direct_s2_hp_gain;
            model.pre_conv_u_gain = pfx.pre_conv_u_gain;
            model.pre_conv_hp_gain = pfx.pre_conv_hp_gain;
            for l in 0..40 {
                model.w_ro[l][6..12].copy_from_slice(&pfx.w_ro[l][6..12]);
            }
            model.fir_l = pfx.fir_l;
            model.fir_r = pfx.fir_r;
        }
        model.tier_overrides[ti] = Some(Box::new(pfx));
    }
    if dims[3] > dims[0] || has_upper_opt {
        model.prefix_override_needed = [false, true, true, true];
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::pass5_emit::{Pass5EmitConfig, encode_model_to_dnam_bin};
    use dnam_vm::math::DefaultMathBackend;
    use dnam_vm::{SonaVm, Tier};

    #[test]
    fn test_extract_stat_256d_gram_and_weighted_cholesky_patch() {
        let runner = TrainRunner::cpu();
        let n = 512_usize;
        let x: Vec<f64> = (0..n)
            .map(|t| 0.25 * (core::f64::consts::TAU * 220.0 * (t as f64) / 48_000.0).sin())
            .collect();
        let tgt_l: Vec<f64> = x.iter().map(|&v| 0.75 * v).collect();
        let tgt_r: Vec<f64> = x.iter().map(|&v| -0.50 * v).collect();

        let mut model = SonaModelF64::new(48_000.0);
        model.oversample_upper_tiers_2x = false;
        assert!(
            extract_stat_256d_gram(
                &runner,
                &model,
                &StereoTrainingPairs {
                    in_l: &x[..16],
                    in_r: &x[..16],
                    target_l: &tgt_l[..16],
                    target_r: &tgt_r[..16],
                },
                0,
                1,
            )
            .is_err()
        );
        assert!(patch_model_readouts_weighted_cholesky(&runner, &mut model, &[], 32).is_err());

        let (gram, cross) = extract_stat_256d_gram(
            &runner,
            &model,
            &StereoTrainingPairs {
                in_l: &x,
                in_r: &x,
                target_l: &tgt_l,
                target_r: &tgt_r,
            },
            32,
            2,
        )
        .unwrap();
        assert_eq!(gram.len(), uplo_u_packed_len(256));
        assert!(gram[0] > 0.0);
        assert!(cross[0][0] > 0.0 && cross[0][1] < 0.0);

        let orig_core = model.core_quads[0];
        patch_model_readouts_weighted_cholesky(
            &runner,
            &mut model,
            &[(&x, &x, &tgt_l, &tgt_r, 1.0)],
            32,
        )
        .unwrap();
        assert_eq!(model.core_quads[0], orig_core);
        assert!((model.direct_s2_u_gain[0] - 0.75).abs() < 0.05);
        assert!((model.direct_s2_u_gain[1] - (-0.50)).abs() < 0.05);

        let bin = encode_model_to_dnam_bin(&model, Pass5EmitConfig::default()).unwrap();
        let mut vm =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Ultra, 48_000.0).unwrap();
        let lat = vm.get_latency_samples();
        let mut x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        x32.resize(n + lat, 0.0);
        let (mut ol, mut or) = (vec![0.0_f32; n + lat], vec![0.0_f32; n + lat]);
        vm.process_block(&x32, &x32, &mut ol, &mut or).unwrap();
        let err: f64 = (64..n)
            .map(|t| {
                (tgt_l[t] - f64::from(ol[lat + t])).powi(2)
                    + (tgt_r[t] - f64::from(or[lat + t])).powi(2)
            })
            .sum::<f64>();
        assert!(err < 1.0e-3, "patched err={err}");

        let mut model_2x = SonaModelF64::new(48_000.0);
        model_2x.oversample_upper_tiers_2x = true;
        patch_model_readouts_weighted_cholesky(
            &runner,
            &mut model_2x,
            &[(&x, &x, &tgt_l, &tgt_r, 1.0)],
            32,
        )
        .unwrap();
        assert!((model_2x.direct_s2_u_gain[0] - 0.75).abs() < 0.05);
        assert_eq!(model_2x.prefix_override_needed, [false, true, true, true]);
        let bin_2x = encode_model_to_dnam_bin(&model_2x, Pass5EmitConfig::default()).unwrap();
        for tier in [Tier::Lite, Tier::Ultra] {
            let mut vm2 =
                SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_2x, tier, 48_000.0).unwrap();
            let lat2 = vm2.get_latency_samples();
            let mut x32_2 = x.iter().map(|&v| v as f32).collect::<Vec<f32>>();
            x32_2.resize(n + lat2, 0.0);
            let (mut ol2, mut or2) = (vec![0.0_f32; n + lat2], vec![0.0_f32; n + lat2]);
            vm2.process_block(&x32_2, &x32_2, &mut ol2, &mut or2)
                .unwrap();
            let err2: f64 = (64..n)
                .map(|t| {
                    (tgt_l[t] - f64::from(ol2[lat2 + t])).powi(2)
                        + (tgt_r[t] - f64::from(or2[lat2 + t])).powi(2)
                })
                .sum::<f64>();
            let sig2: f64 = (64..n)
                .map(|t| tgt_l[t] * tgt_l[t] + tgt_r[t] * tgt_r[t])
                .sum::<f64>();
            assert!(
                err2 / sig2.max(1.0e-12) < 1.0e-3,
                "patched 2x {tier:?} nesr={}",
                err2 / sig2.max(1.0e-12)
            );
        }
    }

    #[test]
    fn test_patch_ozaki_pcg_true_stereo_multi_quad_and_multistem_paths() {
        let runner = TrainRunner::cpu();
        let n = 512_usize;
        let xl: Vec<f64> = (0..n)
            .map(|t| 0.30 * (core::f64::consts::TAU * 220.0 * (t as f64) / 48_000.0).sin())
            .collect();
        let xr: Vec<f64> = (0..n)
            .map(|t| 0.25 * (core::f64::consts::TAU * 370.0 * (t as f64) / 48_000.0).cos())
            .collect();
        let tl: Vec<f64> = xl.iter().map(|&v| 0.65 * v).collect();
        let tr: Vec<f64> = xr.iter().map(|&v| -0.45 * v).collect();

        // 1. True-stereo + multi-quad wet Op-T + active_k = 16 via CPU Ozaki (`force_wide192 = false`).
        let mut m1 = SonaModelF64::new(48_000.0);
        m1.oversample_upper_tiers_2x = false;
        m1.active_kautz_pairs = 16;
        for k in 0..16 {
            m1.kautz[k].r_low = 0.85;
            m1.kautz[k].theta = 0.1 + 0.08 * (k as f64);
            m1.kautz[k].b_gamma = 0.2;
        }
        for q in 0..2 {
            m1.transport_quads[q].input_gains = [0.25; 4];
            m1.transport_quads[q].wet_tap_l = [0.15, 0.0, 0.0, 0.0];
            m1.transport_quads[q].wet_tap_r = [0.0, 0.15, 0.0, 0.0];
        }
        patch_model_readouts_weighted_cholesky_inner(
            &runner,
            &mut m1,
            &[(&xl, &xr, &tl, &tr, 1.0)],
            32,
            false,
            PatchReadoutOptions::default(),
        )
        .unwrap();
        assert_eq!(m1.prefix_override_needed, [false, true, true, true]);
        assert!(m1.tier_overrides.iter().all(Option::is_some));

        // 2. 2x oversampled Ozaki + single-stem PCG path (`use_1x = true`), plus multi-stem + degenerate skips.
        let mut m2 = SonaModelF64::new(48_000.0);
        m2.oversample_upper_tiers_2x = true;
        patch_model_readouts_weighted_cholesky_inner(
            &runner,
            &mut m2,
            &[(&xl, &xr, &tl, &tr, 1.0)],
            32,
            false,
            PatchReadoutOptions::default(),
        )
        .unwrap();
        assert!((m2.direct_s2_u_gain[0] - 0.65).abs() < 0.1);

        let mut m3 = SonaModelF64::new(48_000.0);
        m3.oversample_upper_tiers_2x = false;
        patch_model_readouts_weighted_cholesky_inner(
            &runner,
            &mut m3,
            &[
                (&xl, &xr, &tl, &tr, 0.0), // skipped: non-positive weight
                (&xl[..32], &xr[..32], &tl[..32], &tr[..32], 1.0), // skipped: m < 32
                (&xl, &xr, &tl, &tr, 0.5),
                (&xl, &xr, &tl, &tr, 0.5),
            ],
            32,
            false,
            PatchReadoutOptions::default(),
        )
        .unwrap();
        assert!((m3.direct_s2_u_gain[0] - 0.65).abs() < 0.05);
        assert!(
            patch_model_readouts_weighted_cholesky_inner(
                &runner,
                &mut m3,
                &[(&xl, &xr, &tl, &tr, 0.0)],
                32,
                false,
                PatchReadoutOptions::default(),
            )
            .is_err()
        );

        // Incoherent phase gate (`phase_coherence <= 0.15`) preserves readouts without modification.
        let m3_before = m3.direct_s2_u_gain;
        patch_model_readouts_weighted_cholesky_with_options(
            &runner,
            &mut m3,
            &[(&xl, &xr, &tl, &tr, 1.0)],
            32,
            PatchReadoutOptions {
                phase_coherence: 0.10,
                ..PatchReadoutOptions::default()
            },
        )
        .unwrap();
        assert_eq!(m3.direct_s2_u_gain, m3_before);

        // 3. Single-stem 1x zero-anchor Ozaki nested shortcut (mono features), then non-zero-anchor fallback.
        let xm: Vec<f64> = (0..n)
            .map(|t| (((t * 1_664_525 + 1_013_904_223) % 997) as f64 / 997.0) - 0.5)
            .collect();
        let tl_n: Vec<f64> = (0..n)
            .map(|t| {
                0.4 * xm[t]
                    + if t >= 36 { 0.25 * xm[t - 36] } else { 0.0 }
                    + if t >= 56 { 0.20 * xm[t - 56] } else { 0.0 }
                    + if t >= 100 { 0.15 * xm[t - 100] } else { 0.0 }
            })
            .collect();
        let mut m4 = SonaModelF64::new(48_000.0);
        m4.oversample_upper_tiers_2x = false;
        m4.direct_s2_u_gain = [0.0, 0.0];
        m4.active_fir_taps = 128;
        patch_model_readouts_weighted_cholesky_inner(
            &runner,
            &mut m4,
            &[(&xm, &xm, &tl_n, &tl_n, 1.0)],
            32,
            false,
            PatchReadoutOptions::default(),
        )
        .unwrap();
        assert_eq!(m4.prefix_override_needed, [false; 4]);
        assert!(m4.fir_l[36].abs() > 0.15);
        patch_model_readouts_weighted_cholesky_inner(
            &runner,
            &mut m4,
            &[(&xm, &xm, &tl_n, &tl_n, 1.0)],
            32,
            false,
            PatchReadoutOptions::default(),
        )
        .unwrap();
        assert!(m4.tier_overrides[3].is_some());
    }
}
