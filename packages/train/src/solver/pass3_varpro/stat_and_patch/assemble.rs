//! `256 × 256` `STAT uplo='U'` sufficient-statistics extraction and stereo Gram/RHS assembly
//! with resilient `CPU Wide192` fallback on GPU sentinel failure
//! (`ref[container.proj.stat-uplo-u]`, `ref[train.gram.wide192]`).

use crate::error::TrainError;
use crate::linalg::varpro::assemble_ozaki_normal_equations;
use crate::runner::TrainRunner;
use crate::wide_gram::contract_256d_gram_tiled_wide192;

use super::super::super::model::{SonaModelF64, StereoTrainingPairs};
use super::super::eval_hp_post_for_ro;
use super::super::features::build_pass3_feature_sets;

/// Contracts the `256 × 256` `uplo='U'` Gram matrix (`32,896` scalars) and stereo cross vector
/// (`[[f64; 2]; 256]`) over `model`'s post-warmup Pass-3 feature bus
/// (`ref[container.proj.stat-uplo-u]`, `ref[train.gram.wide192]`).
pub fn extract_stat_256d_gram(
    runner: &TrainRunner,
    model: &SonaModelF64,
    pairs: &StereoTrainingPairs<'_>,
    warmup: usize,
    stride: usize,
) -> Result<(Vec<f64>, [[f64; 2]; 256]), TrainError> {
    let StereoTrainingPairs {
        in_l,
        in_r,
        target_l,
        target_r,
    } = *pairs;
    let n = in_l
        .len()
        .min(in_r.len())
        .min(target_l.len())
        .min(target_r.len());
    let w = warmup.min(n / 4);
    let m = n.saturating_sub(w);
    if m < 32 {
        return Err(TrainError::InvalidDimensions {
            context: "extract_stat_256d_gram",
            expected: 32,
            actual: m,
        });
    }

    let mut m_tmp = model.clone();
    let pairs = StereoTrainingPairs {
        in_l: &in_l[..n],
        in_r: &in_r[..n],
        target_l: &target_l[..n],
        target_r: &target_r[..n],
    };
    let opts = super::super::Pass3VarProOptions::default();
    let mut fset = build_pass3_feature_sets(runner, &mut m_tmp, &pairs, w, opts)?;
    let hp_l = eval_hp_post_for_ro(
        &m_tmp,
        &fset.raw_l_col0,
        fset.raw_l_2x.as_deref(),
        m_tmp.ro_pole_48k,
        w,
        false,
        4,
    );
    fset.feats_l_post[m..(2 * m)].copy_from_slice(&hp_l);

    let active_dim = fset.dims[3].min(256);
    let mut rows = vec![[0.0_f32; 256]; m];
    let mut targets = Vec::with_capacity(m);
    for t in 0..m {
        for c in 0..active_dim {
            rows[t][c] = fset.feats_l_post[c * m + t];
        }
        targets.push([
            f64::from(fset.tgts_l_post[t]),
            f64::from(fset.tgts_r_post[t]),
        ]);
    }
    let weights = vec![1.0_f64; m];
    let (gram_g, cross_vec) =
        contract_256d_gram_tiled_wide192(&rows, &targets, &weights, stride.max(1));
    let mut cross_256 = [[0.0_f64; 2]; 256];
    for (dst, &src) in cross_256.iter_mut().zip(cross_vec.iter()) {
        *dst = src;
    }
    Ok((gram_g, cross_256))
}

pub(super) struct StereoGramRhs {
    pub gram_l: Vec<f64>,
    pub rhs_l: Vec<f64>,
    pub gram_r: Vec<f64>,
    pub rhs_r: Vec<f64>,
}

pub(super) struct StereoGramFeatures<'a> {
    pub feats_l: &'a [f32],
    pub feats_r: &'a [f32],
    pub tgts_l: &'a [f32],
    pub tgts_r: &'a [f32],
    pub num_frames: usize,
    pub dim: usize,
    pub force_wide192: bool,
}

fn assemble_with_cpu_fallback(
    runner: &TrainRunner,
    feats: &[f32],
    tgts: &[f32],
    num_frames: usize,
    dim: usize,
    num_channels: usize,
    force_wide192: bool,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), TrainError> {
    match assemble_ozaki_normal_equations(
        runner,
        feats,
        tgts,
        num_frames,
        dim,
        num_channels,
        force_wide192,
    ) {
        Ok(res) => Ok(res),
        Err(TrainError::GpuBufferMapFailed(_)) => {
            let cpu_runner = TrainRunner::cpu();
            assemble_ozaki_normal_equations(
                &cpu_runner,
                feats,
                tgts,
                num_frames,
                dim,
                num_channels,
                force_wide192,
            )
        }
        Err(err) => Err(err),
    }
}

pub(super) fn assemble_stereo_gram_rhs(
    runner: &TrainRunner,
    inputs: &StereoGramFeatures<'_>,
) -> Result<StereoGramRhs, TrainError> {
    let StereoGramFeatures {
        feats_l,
        feats_r,
        tgts_l,
        tgts_r,
        num_frames,
        dim,
        force_wide192,
    } = *inputs;
    if feats_l == feats_r {
        let mut tgts_lr = Vec::with_capacity(2 * num_frames);
        tgts_lr.extend_from_slice(&tgts_l[..num_frames]);
        tgts_lr.extend_from_slice(&tgts_r[..num_frames]);
        let (gram, rhs_v) = assemble_with_cpu_fallback(
            runner,
            feats_l,
            &tgts_lr,
            num_frames,
            dim,
            2,
            force_wide192,
        )?;
        let rl: Vec<f64> = rhs_v.iter().map(|v| v[0]).collect();
        let rr: Vec<f64> = rhs_v.iter().map(|v| v[1]).collect();
        return Ok(StereoGramRhs {
            gram_l: gram.clone(),
            rhs_l: rl,
            gram_r: gram,
            rhs_r: rr,
        });
    }
    let (gl, rl_v) =
        assemble_with_cpu_fallback(runner, feats_l, tgts_l, num_frames, dim, 1, force_wide192)?;
    let (gr, rr_v) =
        assemble_with_cpu_fallback(runner, feats_r, tgts_r, num_frames, dim, 1, force_wide192)?;
    Ok(StereoGramRhs {
        gram_l: gl,
        rhs_l: rl_v.into_iter().map(|v| v[0]).collect(),
        gram_r: gr,
        rhs_r: rr_v.into_iter().map(|v| v[0]).collect(),
    })
}

pub(super) fn accumulate_weighted_stereo_gram_rhs(
    acc: &mut Option<StereoGramRhs>,
    add: &StereoGramRhs,
    weight: f64,
) {
    let buf = acc.get_or_insert_with(|| StereoGramRhs {
        gram_l: vec![0.0; add.gram_l.len()],
        rhs_l: vec![0.0; add.rhs_l.len()],
        gram_r: vec![0.0; add.gram_r.len()],
        rhs_r: vec![0.0; add.rhs_r.len()],
    });
    for (dst, &val) in buf.gram_l.iter_mut().zip(&add.gram_l) {
        *dst += weight * val;
    }
    for (dst, &val) in buf.rhs_l.iter_mut().zip(&add.rhs_l) {
        *dst += weight * val;
    }
    for (dst, &val) in buf.gram_r.iter_mut().zip(&add.gram_r) {
        *dst += weight * val;
    }
    for (dst, &val) in buf.rhs_r.iter_mut().zip(&add.rhs_r) {
        *dst += weight * val;
    }
}
