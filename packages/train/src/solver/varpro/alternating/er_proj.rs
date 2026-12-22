//! Closed-form `< 0.1 ms` Zone+ERB `f64` `uplo='U'` Cholesky projection of active unlocked
//! linear `[16, 32, 48, 64]` `1x` `T` reflection tap gains (`ADR-0030`,
//! `ref[train.pipeline.nested-varpro-schur]`).

use dnam_vm::bin::{DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT, DNBN_FLAG_WET_POLARITY_INV};

use crate::error::TrainError;
use crate::solver::booster::tier_new_t_refl_range;
use crate::solver::eval::SonaV5EvalConfig;
use crate::solver::eval::t_refl_bptt::{
    ColumnReflFilterSpec, HydratedReflBankF64, TReflStateF64, filter_column_by_hydrated_t_refl_f64,
    step_t_refl_hydrated_forward_f64,
};
use crate::solver::model::{NUM_SPARSE_ER_TAPS_ULTRA, SonaV5ModelF64, SparseErTapF64};

use super::super::basis::{
    SONA_V5_AUX_COL, SONA_V5_G_DI_COL, SonaV5BasisMatrix, pack_model_readout_weights,
};
use super::babai::babai_nearest_plane_uplo_u_f32;
use super::fast_proj::{
    PreweightedVarProContext, form_gram_and_rhs_1ch, solve_exact_fixed_ridge_1ch,
    weight_basis_columns,
};

impl PreweightedVarProContext {
    /// Solves unlocked active linear `[16, 32, 48, 64]` `1x` `T` reflection tap gains
    /// (`delay_samples_48k > 0.0` inside `tier_new_t_refl_range(eval_cfg.tier)`) in `< 0.1 ms`
    /// via closed-form Zone+ERB `f64` `uplo='U'` Cholesky against the current `y_strips` trajectory.
    pub fn project_active_er_gains_uplo_u(
        &self,
        model: &mut SonaV5ModelF64,
        phi_1x: &SonaV5BasisMatrix,
        eval_cfg: &SonaV5EvalConfig,
    ) -> Result<bool, TrainError> {
        if eval_cfg.t_refl_gain == 0.0 {
            return Ok(false);
        }
        let er_range = if self.unlock_from_col == 0 {
            0..SonaV5ModelF64::tier_t_refl_count(eval_cfg.tier)
        } else {
            tier_new_t_refl_range(eval_cfg.tier)
        };
        let active_indices: Vec<usize> = er_range
            .clone()
            .filter(|&r| model.t_reflections[r].delay_samples_48k > 0.0)
            .collect();
        if active_indices.is_empty() {
            return Ok(false);
        }

        let n = self.num_frames.min(phi_1x.num_frames);
        let y_strips = reconstruct_y_strips_trajectory(model, phi_1x, eval_cfg, n);
        let (er_basis, base_l, base_r) = extract_t_refl_tap_basis(
            model,
            phi_1x,
            &y_strips,
            &er_range,
            &active_indices,
            eval_cfg,
            n,
        );

        let er_w = weight_basis_columns(
            &er_basis,
            &self.sqrt_zone,
            &self.erb_filter,
            self.warmup_frames,
        );
        let mut bw_l = vec![0.0_f64; n];
        let mut bw_r = vec![0.0_f64; n];
        self.erb_filter
            .apply_pair(&base_l, &base_r, &mut bw_l, &mut bw_r);
        let w_start = self.warmup_frames.min(n);
        bw_l[..w_start].fill(0.0);
        bw_r[..w_start].fill(0.0);
        for i in w_start..n {
            bw_l[i] = self.yw_l[i] - self.sqrt_zone[i] * bw_l[i];
            bw_r[i] = self.yw_r[i] - self.sqrt_zone[i] * bw_r[i];
        }

        let m_er = active_indices.len();
        let gl = solve_exact_fixed_ridge_1ch(
            &er_w.cols_l,
            n,
            0,
            m_er,
            &bw_l,
            self.warmup_frames,
            self.fixed_ridge,
        )?;
        let is_mono = (model.header_flags & DNBN_FLAG_STEREO_OUT) == 0
            && (model.header_flags & DNBN_FLAG_SINGLE_INPUT) != 0;
        let gr = if is_mono {
            gl.clone()
        } else {
            solve_exact_fixed_ridge_1ch(
                &er_w.cols_r,
                n,
                0,
                m_er,
                &bw_r,
                self.warmup_frames,
                self.fixed_ridge,
            )?
        };
        for (k, &r) in active_indices.iter().enumerate() {
            model.t_reflections[r].gain_l = gl[k].clamp(-2.0, 2.0);
            model.t_reflections[r].gain_r = gr[k].clamp(-2.0, 2.0);
        }
        Ok(true)
    }

    /// Snaps unlocked active linear `[16, 32, 48, 64]` `1x` `T` reflection tap gains (`f64 -> f32`)
    /// via curvature-ordered backward Cholesky Babai Nearest-Plane (`GPTQ`) over the exact
    /// Zone+ERB reflection-tap Gram, leaving lower-tier taps (`< er_range.start`) `0-ULP` untouched.
    pub fn snap_active_er_gains_babai_f32(
        &self,
        model: &mut SonaV5ModelF64,
        phi_1x: &SonaV5BasisMatrix,
        eval_cfg: &SonaV5EvalConfig,
    ) -> Result<bool, TrainError> {
        if eval_cfg.t_refl_gain == 0.0 {
            return Ok(false);
        }
        let er_range = if self.unlock_from_col == 0 {
            0..SonaV5ModelF64::tier_t_refl_count(eval_cfg.tier)
        } else {
            tier_new_t_refl_range(eval_cfg.tier)
        };
        let active_indices: Vec<usize> = er_range
            .clone()
            .filter(|&r| model.t_reflections[r].delay_samples_48k > 0.0)
            .collect();
        if active_indices.is_empty() {
            return Ok(false);
        }

        let n = self.num_frames.min(phi_1x.num_frames);
        let y_strips = reconstruct_y_strips_trajectory(model, phi_1x, eval_cfg, n);
        let (er_basis, _, _) = extract_t_refl_tap_basis(
            model,
            phi_1x,
            &y_strips,
            &er_range,
            &active_indices,
            eval_cfg,
            n,
        );
        let er_w = weight_basis_columns(
            &er_basis,
            &self.sqrt_zone,
            &self.erb_filter,
            self.warmup_frames,
        );
        let m_er = active_indices.len();
        let zero_tgt = vec![0.0_f64; n];
        let (gram_l, _) =
            form_gram_and_rhs_1ch(&er_w.cols_l, n, 0, m_er, &zero_tgt, self.warmup_frames);
        let cur_l: Vec<f64> = active_indices
            .iter()
            .map(|&r| model.t_reflections[r].gain_l.clamp(-2.0, 2.0))
            .collect();
        let ql = babai_nearest_plane_uplo_u_f32(&gram_l, &cur_l, 0)?;

        let is_mono = (model.header_flags & DNBN_FLAG_STEREO_OUT) == 0
            && (model.header_flags & DNBN_FLAG_SINGLE_INPUT) != 0;
        let qr = if is_mono {
            ql.clone()
        } else {
            let (gram_r, _) =
                form_gram_and_rhs_1ch(&er_w.cols_r, n, 0, m_er, &zero_tgt, self.warmup_frames);
            let cur_r: Vec<f64> = active_indices
                .iter()
                .map(|&r| model.t_reflections[r].gain_r.clamp(-2.0, 2.0))
                .collect();
            babai_nearest_plane_uplo_u_f32(&gram_r, &cur_r, 0)?
        };
        for (k, &r) in active_indices.iter().enumerate() {
            model.t_reflections[r].gain_l = ql[k].clamp(-2.0, 2.0);
            model.t_reflections[r].gain_r = qr[k].clamp(-2.0, 2.0);
        }
        Ok(true)
    }
}

fn reconstruct_y_strips_trajectory(
    model: &SonaV5ModelF64,
    phi_1x: &SonaV5BasisMatrix,
    eval_cfg: &SonaV5EvalConfig,
    n: usize,
) -> Vec<[f64; 2]> {
    let (wl, wr) = pack_model_readout_weights(model, eval_cfg.tier);
    let mut y_strips = vec![[0.0_f64; 2]; n];
    for c in 0..phi_1x.dim {
        if c == SONA_V5_G_DI_COL || c == SONA_V5_AUX_COL {
            continue;
        }
        if wl[c] != 0.0 {
            let cl = phi_1x.col_l(c);
            for (i, ys) in y_strips.iter_mut().enumerate().take(n) {
                ys[0] += wl[c] * cl[i];
            }
        }
        if wr[c] != 0.0 {
            let cr = phi_1x.col_r(c);
            for (i, ys) in y_strips.iter_mut().enumerate().take(n) {
                ys[1] += wr[c] * cr[i];
            }
        }
    }
    y_strips
}

#[allow(clippy::too_many_arguments)]
fn extract_t_refl_tap_basis(
    model: &SonaV5ModelF64,
    phi_1x: &SonaV5BasisMatrix,
    y_strips: &[[f64; 2]],
    er_range: &core::ops::Range<usize>,
    active_indices: &[usize],
    eval_cfg: &SonaV5EvalConfig,
    n: usize,
) -> (SonaV5BasisMatrix, Vec<f64>, Vec<f64>) {
    let polarity_sign = if (model.header_flags & DNBN_FLAG_WET_POLARITY_INV) != 0 {
        -1.0
    } else {
        1.0
    };
    let scale = polarity_sign * model.tier_gain_trim[eval_cfg.tier.index()].clamp(0.0625, 16.0);
    let g_refl = eval_cfg.t_refl_gain;
    let sr = eval_cfg.sample_rate_hz.max(44_100.0);

    // 1. Base contribution: y_strips + G_di * u_pdc + locked prefix reflections (< er_range.start).
    let u_pdc_l = phi_1x.col_l(SONA_V5_G_DI_COL);
    let u_pdc_r = phi_1x.col_r(SONA_V5_G_DI_COL);
    let mut base_l = vec![0.0_f64; n];
    let mut base_r = vec![0.0_f64; n];
    let mut locked_st = TReflStateF64::default();
    let n_locked = er_range.start.min(NUM_SPARSE_ER_TAPS_ULTRA);
    let locked_bank = HydratedReflBankF64::hydrate(&model.t_reflections[..], n_locked, sr);
    for t in 0..n {
        let locked_acc = if !locked_bank.is_empty() {
            step_t_refl_hydrated_forward_f64(
                &locked_bank,
                [0.0, 0.0],
                0,
                y_strips[t],
                &mut locked_st,
            )
            .1
        } else {
            [0.0, 0.0]
        };
        base_l[t] =
            scale * (y_strips[t][0] + model.g_di_lr[0] * u_pdc_l[t] + g_refl * locked_acc[0]);
        base_r[t] =
            scale * (y_strips[t][1] + model.g_di_lr[1] * u_pdc_r[t] + g_refl * locked_acc[1]);
    }

    // 2. Per-tap Catmull-Rom + 1-pole damped reflection column for each unlocked active tap.
    let m_er = active_indices.len();
    let mut cols_l = vec![0.0_f64; m_er * n];
    let mut cols_r = vec![0.0_f64; m_er * n];
    let ys_l: Vec<f64> = y_strips.iter().take(n).map(|lr| lr[0]).collect();
    let ys_r: Vec<f64> = y_strips.iter().take(n).map(|lr| lr[1]).collect();

    for (k, &r) in active_indices.iter().enumerate() {
        let unit_tap = [SparseErTapF64 {
            delay_samples_48k: model.t_reflections[r].delay_samples_48k,
            gain_l: 1.0,
            gain_r: 1.0,
            damp_log2_fc_hz: model.t_reflections[r].damp_log2_fc_hz,
        }];
        let unit_bank = HydratedReflBankF64::hydrate(&unit_tap, 1, sr);
        let cl = &mut cols_l[k * n..(k + 1) * n];
        let cr = &mut cols_r[k * n..(k + 1) * n];
        let col_spec = ColumnReflFilterSpec {
            mono_4lane: false,
            include_direct: false,
            scale: scale * g_refl,
            g_refl: 1.0,
        };
        filter_column_by_hydrated_t_refl_f64(&unit_bank, &ys_l, &ys_r, col_spec, cl, cr);
    }

    (
        SonaV5BasisMatrix {
            dim: m_er,
            num_frames: n,
            tier: eval_cfg.tier,
            mono_4lane: false,
            pss_period_frames: None,
            cols_l,
            cols_r,
        },
        base_l,
        base_r,
    )
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::Tier;

    use crate::solver::booster::set_strip_unity_passthrough_with_gain;
    use crate::solver::eval::eval_v5_model_forward;
    use crate::solver::model::{SparseErTapF64, StereoTrainingPairs};
    use crate::solver::varpro::extract_v5_basis_matrix_1x;

    use super::*;

    #[test]
    fn test_project_active_er_gains_uplo_u_recovers_exact_reflection_taps() {
        let sr = 48_000.0;
        let n = 512;
        let in_l: Vec<f64> = (0..n)
            .map(|i| 0.5 * (TAU * 330.0 * (i as f64) / sr).sin())
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|i| 0.45 * (TAU * 470.0 * (i as f64) / sr).cos())
            .collect();
        let mut ref_m = SonaV5ModelF64::new(sr);
        ref_m.oversample_factor = 1;
        ref_m.header_flags = DNBN_FLAG_STEREO_OUT;
        set_strip_unity_passthrough_with_gain(&mut ref_m.strips[0], [0.8, 0.75]);
        ref_m.g_di_lr = [0.1, -0.08];
        ref_m.t_reflections[0] = SparseErTapF64 {
            delay_samples_48k: 48.375,
            gain_l: 0.35,
            gain_r: -0.28,
            damp_log2_fc_hz: 11.5,
        };
        ref_m.t_reflections[1] = SparseErTapF64 {
            delay_samples_48k: 96.5,
            gain_l: -0.22,
            gain_r: 0.19,
            damp_log2_fc_hz: 10.8,
        };
        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        let ref_fwd = eval_v5_model_forward(&ref_m, &in_l, &in_r, &eval_cfg).unwrap();
        let ctx = PreweightedVarProContext::build(
            StereoTrainingPairs {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &ref_fwd.out_l,
                target_r: &ref_fwd.out_r,
            },
            sr,
            16,
            1.0e-12,
            0.95,
            0,
        )
        .unwrap();

        let mut fit_m = ref_m.clone();
        fit_m.t_reflections[0].gain_l = 0.0;
        fit_m.t_reflections[0].gain_r = 0.0;
        fit_m.t_reflections[1].gain_l = 0.0;
        fit_m.t_reflections[1].gain_r = 0.0;
        let phi = extract_v5_basis_matrix_1x(&fit_m, &in_l, &in_r, &eval_cfg).unwrap();
        assert!(
            ctx.project_active_er_gains_uplo_u(&mut fit_m, &phi, &eval_cfg)
                .unwrap()
        );
        assert!((fit_m.t_reflections[0].gain_l - 0.35).abs() < 1.0e-4);
        assert!((fit_m.t_reflections[0].gain_r + 0.28).abs() < 1.0e-4);
        assert!((fit_m.t_reflections[1].gain_l + 0.22).abs() < 1.0e-4);
        assert!((fit_m.t_reflections[1].gain_r - 0.19).abs() < 1.0e-4);
    }
}
