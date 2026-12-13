//! Closed-form `< 0.1 ms` Zone+ERB `f64` `uplo='U'` Cholesky projection of active unlocked
//! linear `T_sparse_ER` reflection tap gains (`ADR-0030`, `ref[train.pipeline.nested-varpro-schur]`).

use dnam_kernels::{ER_SPARSE_RING_CAP, ER_SPARSE_RING_MASK};
use dnam_vm::bin::{DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT, DNBN_FLAG_WET_POLARITY_INV};

use crate::error::TrainError;
use crate::solver::booster::tier_new_er_range;
use crate::solver::eval::SonaV5EvalConfig;
use crate::solver::eval::node2_bptt::{
    Node2CabAndErStateF64, Node2Step1Params, ResolvedLModalF64, ResolvedSparseErTapF64,
    step_node2_cab_and_er_forward,
};
use crate::solver::model::SonaV5ModelF64;

use super::super::basis::{
    SONA_V5_AUX_COL, SONA_V5_G_DI_COL, SonaV5BasisMatrix, pack_model_readout_weights,
};
use super::fast_proj::{
    PreweightedVarProContext, solve_exact_fixed_ridge_1ch, weight_basis_columns,
};

impl PreweightedVarProContext {
    /// Solves unlocked active linear `T_sparse_ER` tap gains (`delay_samples_48k > 0.0` inside
    /// `tier_new_er_range(eval_cfg.tier)`) in `< 0.1 ms` via closed-form Zone+ERB `f64` `uplo='U'`
    /// Cholesky against the current `s_cab` trajectory.
    pub fn project_active_er_gains_uplo_u(
        &self,
        model: &mut SonaV5ModelF64,
        phi_1x: &SonaV5BasisMatrix,
        eval_cfg: &SonaV5EvalConfig,
    ) -> Result<bool, TrainError> {
        let er_range = if self.unlock_from_col == 0 {
            0..SonaV5ModelF64::tier_t_sparse_er_count(eval_cfg.tier)
        } else {
            tier_new_er_range(eval_cfg.tier)
        };
        let active_indices: Vec<usize> = er_range
            .clone()
            .filter(|&r| model.t_sparse_er[r].delay_samples_48k > 0.0)
            .collect();
        if active_indices.is_empty() {
            return Ok(false);
        }

        let n = self.num_frames.min(phi_1x.num_frames);
        let s_cab = reconstruct_s_cab_trajectory(model, phi_1x, eval_cfg, n);
        let (er_basis, base_l, base_r) =
            extract_er_tap_basis(model, &s_cab, &er_range, &active_indices, eval_cfg, n);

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
            model.t_sparse_er[r].gain_l = gl[k].clamp(-2.0, 2.0);
            model.t_sparse_er[r].gain_r = gr[k].clamp(-2.0, 2.0);
        }
        Ok(true)
    }
}

fn reconstruct_s_cab_trajectory(
    model: &SonaV5ModelF64,
    phi_1x: &SonaV5BasisMatrix,
    eval_cfg: &SonaV5EvalConfig,
    n: usize,
) -> Vec<[f64; 2]> {
    let n_dense = SonaV5ModelF64::tier_t_dense_taps(eval_cfg.tier);
    let n_modal = SonaV5ModelF64::tier_l_modal_count(eval_cfg.tier);
    let (wl, wr) = pack_model_readout_weights(model, eval_cfg.tier);

    let mut s_core_l = vec![0.0_f64; n];
    let mut s_core_r = vec![0.0_f64; n];
    for c in 0..phi_1x.dim {
        if c == SONA_V5_G_DI_COL || c == SONA_V5_AUX_COL {
            continue;
        }
        if wl[c] != 0.0 {
            let cl = phi_1x.col_l(c);
            for i in 0..n {
                s_core_l[i] += wl[c] * cl[i];
            }
        }
        if wr[c] != 0.0 {
            let cr = phi_1x.col_r(c);
            for i in 0..n {
                s_core_r[i] += wr[c] * cr[i];
            }
        }
    }
    let u_pdc_l = phi_1x.col_l(SONA_V5_G_DI_COL);
    let u_pdc_r = phi_1x.col_r(SONA_V5_G_DI_COL);
    let l_modal: Vec<ResolvedLModalF64> = (0..n_modal)
        .map(|i| ResolvedLModalF64::from_biquad(&model.l_modal[i], eval_cfg.sample_rate_hz))
        .collect();
    let s1_params = Node2Step1Params {
        n_dense,
        t_dense_l: &model.t_dense_l,
        t_dense_r: &model.t_dense_r,
        n_modal,
        l_modal: &l_modal,
        g_di_lr: [0.0, 0.0],
        pdc_samples: 0,
        mono_fast: false,
    };
    let mut n2_state = Node2CabAndErStateF64::default();
    let mut s_cab = vec![[0.0_f64; 2]; n];
    for t in 0..n {
        let (cab, _, _) = step_node2_cab_and_er_forward(
            &mut n2_state,
            [s_core_l[t], s_core_r[t]],
            [0.0, 0.0],
            &s1_params,
            &[],
            false,
        );
        s_cab[t] = [
            cab[0] + model.g_di_lr[0] * u_pdc_l[t],
            cab[1] + model.g_di_lr[1] * u_pdc_r[t],
        ];
    }
    s_cab
}

fn extract_er_tap_basis(
    model: &SonaV5ModelF64,
    s_cab: &[[f64; 2]],
    er_range: &core::ops::Range<usize>,
    active_indices: &[usize],
    eval_cfg: &SonaV5EvalConfig,
    n: usize,
) -> (SonaV5BasisMatrix, Vec<f64>, Vec<f64>) {
    let n_er = SonaV5ModelF64::tier_t_sparse_er_count(eval_cfg.tier);
    let polarity_sign = if (model.header_flags & DNBN_FLAG_WET_POLARITY_INV) != 0 {
        -1.0
    } else {
        1.0
    };
    let scale = polarity_sign * model.tier_gain_trim[eval_cfg.tier.index()].clamp(0.0625, 16.0);
    let all_taps: Vec<ResolvedSparseErTapF64> = (0..n_er)
        .map(|r| {
            let mut unit = model.t_sparse_er[r];
            if r >= er_range.start && r < er_range.end {
                unit.gain_l = 1.0;
                unit.gain_r = 1.0;
            }
            ResolvedSparseErTapF64::from_tap(&unit, eval_cfg.sample_rate_hz)
        })
        .collect();

    let m_er = active_indices.len();
    let mut base_l = vec![0.0_f64; n];
    let mut base_r = vec![0.0_f64; n];
    let mut cols_l = vec![0.0_f64; m_er * n];
    let mut cols_r = vec![0.0_f64; m_er * n];
    let mut ring = vec![[0.0_f64; 2]; ER_SPARSE_RING_CAP];
    let mut damp = vec![[0.0_f64; 2]; n_er];
    let mut pos = 0_usize;

    for t in 0..n {
        ring[pos] = s_cab[t];
        let mut locked_acc = [0.0_f64; 2];
        for (r, tap) in all_taps.iter().enumerate() {
            if !tap.active {
                continue;
            }
            let x0 = ring[pos.wrapping_sub(tap.d_int) & ER_SPARSE_RING_MASK];
            let x1 = ring[pos.wrapping_sub(tap.d_int + 1) & ER_SPARSE_RING_MASK];
            let one_m_f = 1.0 - tap.frac;
            let one_m_p = 1.0 - tap.damp_p;
            let mut y = [0.0_f64; 2];
            for ch in 0..2 {
                let raw = one_m_f * x0[ch] + tap.frac * x1[ch];
                y[ch] = if tap.has_damp {
                    let ny = one_m_p * raw + tap.damp_p * damp[r][ch];
                    damp[r][ch] = ny;
                    ny
                } else {
                    raw
                };
            }
            if r < er_range.start {
                locked_acc[0] += tap.gain[0] * y[0];
                locked_acc[1] += tap.gain[1] * y[1];
            } else if let Some(k) = active_indices.iter().position(|&idx| idx == r) {
                cols_l[k * n + t] = scale * y[0];
                cols_r[k * n + t] = scale * y[1];
            }
        }
        pos = (pos + 1) & ER_SPARSE_RING_MASK;
        base_l[t] = scale * (eval_cfg.tank_dry_mix * s_cab[t][0] + locked_acc[0]);
        base_r[t] = scale * (eval_cfg.tank_dry_mix * s_cab[t][1] + locked_acc[1]);
    }

    (
        SonaV5BasisMatrix {
            dim: m_er,
            num_frames: n,
            tier: eval_cfg.tier,
            mono_4lane: false,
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
        ref_m.g_di_lr = [0.8, 0.75];
        ref_m.t_sparse_er[0] = SparseErTapF64 {
            delay_samples_48k: 48.0,
            gain_l: 0.35,
            gain_r: -0.28,
            damp_log2_fc_hz: 11.5,
        };
        ref_m.t_sparse_er[1] = SparseErTapF64 {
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
        fit_m.t_sparse_er[0].gain_l = 0.0;
        fit_m.t_sparse_er[0].gain_r = 0.0;
        fit_m.t_sparse_er[1].gain_l = 0.0;
        fit_m.t_sparse_er[1].gain_r = 0.0;
        let phi = extract_v5_basis_matrix_1x(&fit_m, &in_l, &in_r, &eval_cfg).unwrap();
        assert!(
            ctx.project_active_er_gains_uplo_u(&mut fit_m, &phi, &eval_cfg)
                .unwrap()
        );
        assert!((fit_m.t_sparse_er[0].gain_l - 0.35).abs() < 1.0e-4);
        assert!((fit_m.t_sparse_er[0].gain_r + 0.28).abs() < 1.0e-4);
        assert!((fit_m.t_sparse_er[1].gain_l + 0.22).abs() < 1.0e-4);
        assert!((fit_m.t_sparse_er[1].gain_r - 0.19).abs() < 1.0e-4);
    }
}
